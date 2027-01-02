"""LLM client for OpenAI-compatible Chat Completions API.

This module provides an async HTTP client for LLM chat completions. It handles:
- Session lifecycle (start/stop with aiohttp)
- Request/response logging with timing and token usage
- Error handling and propagation

Logging:
    - INFO: client started/stopped, chat completion returned with metadata
    - DEBUG: chat completion request (message count, tool count)
    - ERROR: HTTP errors from the API

Token usage is extracted from the response's `usage` field. If the API doesn't
provide usage data, the fields are logged as `None`.
"""

import asyncio
import contextlib
import logging
import re
import time
import uuid
from typing import Any

import aiohttp

from corvidae.attribution import get_attribution, lease_scope
from corvidae.lease import ProviderLeases

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
ERROR_BODY_CHARS = 2000
# The wait for an unloaded router model is fixed: the key that set it decided
# only how long the user waited before being told, and the turn retries anyway
# (#956).
MODEL_NOT_LOADED_WAIT = 60.0
# Minimum sleep between "model is not loaded" retries, so a zero backoff
# config cannot spin without spending the wait budget.
MODEL_NOT_LOADED_MIN_DELAY = 1.0
# llama-server router's 400 body when the requested model is unloaded and
# --no-models-autoload is set (tools/server/server-models.cpp,
# router_validate_model).
MODEL_NOT_LOADED_MARKER = "model is not loaded"

logger = logging.getLogger(__name__)

# Stages already logged for an unleased chat call (#363, #986). Module scope is
# process scope: clients are rebuilt on config reload and must not re-warn.
_unleased_warned_stages: set[str] = set()

# Text shaped like a chat-template control token (<|endoftext|>, <|im_start|>)
# or a bare reasoning/tool tag (<think>, <tool_call>, <tool_response> and their
# closing forms). llama-server tokenizes request content with parse_special, so
# a literal one in any message becomes the real token: the model copies it and
# generation stops, or it injects template structure (#356, #355). The tags are
# added tokens, so parse_special=false would not stop them either (#553).
CONTROL_TOKEN_RE = re.compile(r"<(\|[^|<>\s]{1,40}\|>|/?(?:think|tool_call|tool_response)>)")
# A zero-width space after the "<" keeps the text readable but untokenizable
# as the control token.
CONTROL_TOKEN_DEFANGED = "<\u200b\\1"


def defang_control_tokens(value: Any) -> Any:
    """Return value with every control-token-shaped string made inert.

    Walks dicts and lists and rewrites string values, returning new
    containers so the caller's messages (the window, the stored history)
    are never mutated. A pure function of its input, so the same messages
    always produce the same prompt and the KV-cache prefix stays stable.
    """
    # Strings: rewrite matches; unmatched text comes back unchanged.
    if isinstance(value, str):
        return CONTROL_TOKEN_RE.sub(CONTROL_TOKEN_DEFANGED, value)
    # Containers: rebuild with each value defanged; keys are framework-built.
    if isinstance(value, dict):
        return {key: defang_control_tokens(item) for key, item in value.items()}
    if isinstance(value, list):
        return [defang_control_tokens(item) for item in value]
    # Anything else (numbers, None, booleans) carries no text.
    return value


def split_raw_reasoning(message: dict) -> bool:
    """Split a raw reply's <think> block into reasoning_content, in place.

    Returns True when the reply is cut off: it opened reasoning and never
    closed it. A server's parsed reasoning cannot tell a cut-off from a
    decline (both arrive as empty content); a missing </think> in the raw
    text can. shortcut: assumes the chat template forces thinking open, so
    set llm.profiles.<profile>.raw_reasoning only on endpoints whose template does;
    elsewhere every reply without a </think> would read as cut off.
    """
    # Drop an optional opening tag and the whitespace after it.
    text = message["content"].lstrip()
    if text.startswith("<think>"):
        text = text[len("<think>"):].lstrip()
    reasoning, closed, rest = text.partition("</think>")
    # Reasoning is everything before the close; the rest is the reply.
    message["reasoning_content"] = reasoning.strip("\n")
    message["content"] = rest.lstrip()
    # No close tag means the reasoning never finished.
    return not closed


def cut_reopened_reasoning(message: dict) -> str | None:
    """Cut a split reply's content at a reopened reasoning block, in place.

    Searches the post-split ``content`` for the first ``<think>`` or
    ``</think>``. When one is found, ``content`` becomes the text before it
    (trailing whitespace stripped) and the tail from the tag on is returned;
    ``reasoning_content`` is untouched. Returns None when there is no tag.
    """
    # Find the earliest reasoning tag of either spelling in the reply text.
    content = message["content"]
    match = re.search(r"</?think>", content)
    if match is None:
        return None
    # Keep the answer before the tag; hand the dropped tail back to the caller.
    message["content"] = content[: match.start()].rstrip()
    return content[match.start():]


class LLMHTTPError(aiohttp.ClientResponseError):
    """A non-2xx LLM API response, carrying the response body and model.

    Subclasses ClientResponseError so existing handlers keep working; the
    extra fields let error handlers (resolve_agent_turn_error) tell failures apart.
    """

    def __init__(self, cause: aiohttp.ClientResponseError, body: str, model: str) -> None:
        super().__init__(
            request_info=cause.request_info,
            history=cause.history,
            status=cause.status,
            message=cause.message,
            headers=cause.headers,
        )
        self.body = body
        self.model = model


def _body_says_not_loaded(status: int, body: str) -> bool:
    """Whether a response is the router's 'model is not loaded' 400."""
    return status == 400 and isinstance(body, str) and MODEL_NOT_LOADED_MARKER in body


def is_model_not_loaded(error: BaseException) -> bool:
    """Whether error is an LLMHTTPError for an unloaded backend model."""
    return isinstance(error, LLMHTTPError) and _body_says_not_loaded(error.status, error.body)


def is_backend_unreachable(error: BaseException) -> bool:
    """Connection-class failure: the server could not be reached (connect
    refused, reset, disconnected), or its router has no model loaded.

    Timeouts are excluded: aiohttp's timeout classes are both
    ClientConnectionError and TimeoutError, and a timeout is not retried.
    """
    # The router's "model is not loaded" is retried like a refused connection.
    if is_model_not_loaded(error):
        return True
    # Any other connection-class error counts unless it is also a timeout.
    return isinstance(error, aiohttp.ClientConnectionError) and not isinstance(
        error, TimeoutError
    )


class LLMClient:
    """Async client for OpenAI-compatible Chat Completions API.

    The client maintains an aiohttp session with optional Bearer auth.
    All requests include timing and token usage logging.

    Attributes:
        base_url: API base URL (e.g., "http://localhost:8080")
        model: Model name for requests (e.g., "llama3.1")
        api_key: Optional API key for Bearer auth
        session: aiohttp session (created by start(), closed by stop())
        observer: Optional observation seam — any object with async
            ``request(**kwargs)`` and ``response(**kwargs)`` methods.
            Default None (behavior is byte-for-byte unobserved). This
            module stays free of plugin-system imports; LLMPlugin injects
            an observer that bridges to the hook system. Observer failures
            are logged and never break an LLM call. Exactly one response
            callback fires per chat() call (retried transient attempts do
            not fire it).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        extra_body: dict | None = None,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        retry_max_delay: float = 60.0,
        timeout: float | None = None,
        document_prefix: str = "",
        query_prefix: str = "",
        model_not_loaded_wait: float = MODEL_NOT_LOADED_WAIT,
        raw_reasoning: bool = False,
        reasoning_reopened: str = "truncate",
    ) -> None:
        """Initialize the LLM client.

        Args:
            base_url: API base URL (trailing slash will be stripped)
            model: Model identifier to use in requests
            api_key: Optional Bearer token for authentication
            extra_body: Optional dict of extra fields merged into every
                        chat request payload (instance-level defaults).
                        Call-level extra_body passed to chat() overrides
                        these when keys conflict.
            max_retries: Max retry attempts on transient errors (default 3).
                         Set to 0 to disable retries.
            retry_base_delay: Base delay in seconds for exponential backoff.
            retry_max_delay: Maximum delay cap in seconds.
            timeout: Total HTTP timeout in seconds per LLM request.
                     None sets no timeout at all (the request is
                     sent with ClientTimeout(total=None)).
            document_prefix: String prepended to every text when kind='document'.
                             Defaults to '' (no prefix).
            query_prefix: String prepended to every text when kind='query'.
                          Defaults to '' (no prefix).
            model_not_loaded_wait: Total seconds to keep retrying while the
                          server reports the model is not loaded (a
                          llama-server router with --no-models-autoload).
                          Independent of max_retries. 0 disables.
            raw_reasoning: The endpoint returns reasoning inline in
                          ``content``, closed by ``</think>``; chat() splits
                          it into ``reasoning_content`` and flags a reply
                          with no ``</think>`` as cut off (#355). A call
                          that sends ``response_format`` runs in the
                          server's parsed mode instead: ``reasoning_format``
                          is dropped from it and its reply is not split
                          (#360).
            reasoning_reopened: What the agent does with a final reply that
                          reopens reasoning after its answer (raw mode
                          only): "truncate" (default) or "rerun". chat()
                          always cuts such a reply at the second block and
                          flags it; only the agent's turn loop acts on
                          "rerun" (#348).
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.extra_body = extra_body
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        self.timeout = (
            aiohttp.ClientTimeout(total=timeout) if timeout is not None else None
        )
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self.model_not_loaded_wait = model_not_loaded_wait
        self.raw_reasoning = raw_reasoning
        self.reasoning_reopened = reasoning_reopened
        self.session: aiohttp.ClientSession | None = None
        self.observer: object | None = None
        # The lease table of this client's provider, set by LLMPlugin when the
        # provider declares heads; None leaves every call unleased (#364).
        self.leases: ProviderLeases | None = None

    async def _fire_observer(self, method: str, **kwargs) -> None:
        """Invoke an observer callback, swallowing (but logging) its errors.

        A metering bug must never take down an LLM call, so each observer
        invocation is individually wrapped.
        """
        if self.observer is None:
            return
        try:
            await getattr(self.observer, method)(**kwargs)
        except Exception:
            logger.warning(
                "LLM observer %s callback failed", method, exc_info=True
            )

    def _retry_delay(
        self, attempt: int, retry_after: str | None = None
    ) -> float:
        """Compute retry delay with exponential backoff.

        Honors Retry-After header (integer/float seconds) when present.
        Falls back to exponential backoff for unparseable values.
        """
        if retry_after is not None:
            try:
                return min(float(retry_after), self.retry_max_delay)
            except ValueError:
                pass
        # Cap the exponent: past 2**30 the delay is pinned at the max anyway,
        # and an unbounded one overflows float conversion on long waits.
        return min(self.retry_base_delay * (2 ** min(attempt, 30)), self.retry_max_delay)

    async def start(self) -> None:
        """Create the aiohttp session with optional auth header.

        Logs an INFO message with base_url and model.
        """
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self.session = aiohttp.ClientSession(headers=headers)

        logger.info(
            "client started",
            extra={"base_url": self.base_url, "model": self.model},
        )

    async def stop(self) -> None:
        """Close the aiohttp session.

        Logs an INFO message. Safe to call if session is None.
        """
        if self.session:
            await self.session.close()

        logger.info("client stopped")

    def request_model(self, extra_body: dict | None = None) -> str:
        """The model name a chat call with ``extra_body`` is sent with.

        ``chat`` builds its payload's ``model`` from this, so the two cannot
        drift: the configured model, overridden by the instance ``extra_body``
        and then the call's ``extra_body`` (a ``model`` key in either wins).
        ``embed`` deliberately does not use it: it sends ``self.model``.
        """
        model = self.model
        # Instance defaults first, then the call-level override, as in chat().
        for body in (self.extra_body, extra_body):
            if body and "model" in body:
                model = body["model"]
        return model

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        extra_body: dict | None = None,
    ) -> dict:
        """Send a chat completion request.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            tools: Optional list of tool schemas for function calling
            extra_body: Optional dict of extra fields to merge into request payload

        Returns:
            Full response dict from the API (includes choices, usage, etc.)

        Raises:
            RuntimeError: If start() was not called
            aiohttp.ClientResponseError: On non-2xx HTTP status

        Logs:
            DEBUG: Request metadata (message count, tool count)
            INFO: Response metadata (latency_ms, token counts, model)
            ERROR: HTTP failure with status code
        """
        if self.session is None:
            raise RuntimeError("LLMClient.start() must be called before chat()")

        # A keyed call goes straight to the request path under its own key.
        attribution = get_attribution()
        if attribution.get("lease_key"):
            return await self._chat(messages, tools, extra_body)

        # No lease key: a plugin forgot its lease_scope. The call is not
        # refused (fail soft), but it runs under a synthetic per-stage key so
        # it counts against a bounded provider's heads, and the miss is logged
        # at ERROR once per stage per process, then DEBUG (#986). embed()
        # never reaches here, so it never logs this.
        stage = attribution.get("stage") or "(none)"
        synthetic_key = f"unleased:{stage}"
        level = logging.DEBUG if stage in _unleased_warned_stages else logging.ERROR
        _unleased_warned_stages.add(stage)
        logger.log(
            level,
            "chat call for stage %s on channel %s (model %s) has no lease key; "
            "it runs under the synthetic key %s instead. Open "
            "corvidae.attribution.lease_scope(<queue key>) around it (logged "
            "once per stage at ERROR; later calls log at DEBUG)",
            stage, attribution.get("channel_id") or "(none)", self.model,
            synthetic_key,
        )
        with lease_scope(synthetic_key):
            return await self._chat(messages, tools, extra_body)

    async def _chat(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        extra_body: dict | None,
    ) -> dict:
        """The request path of ``chat``, run once the call has a lease key."""
        attribution = get_attribution()

        logger.debug(
            "chat completion request",
            extra={
                "message_count": len(messages),
                "tool_count": len(tools) if tools else 0,
            },
        )

        # Every chat role and caller passes through here, so this is the one
        # place control-token strings are made inert before they leave (#356).
        payload = {
            "model": self.request_model(extra_body),
            "messages": defang_control_tokens(messages),
        }
        if tools:
            payload["tools"] = tools
        if self.extra_body:
            payload.update(self.extra_body)  # instance defaults
        if extra_body:
            payload.update(extra_body)  # call-level override wins

        # Raw mode is decided per call (#360): a call that sends
        # response_format needs the server's parsed mode, since llama-server
        # can't apply a JSON-schema grammar with reasoning_format: none (400).
        # Such a call drops reasoning_format from this payload only and is
        # not split below. shortcut: relies on the server's own default being
        # a parsed mode; a server started with --reasoning-format none still
        # rejects schema calls. Upgrade to an explicit override if one appears.
        raw = self.raw_reasoning and "response_format" not in payload
        if self.raw_reasoning and not raw:
            payload.pop("reasoning_format", None)

        # The model this request is actually sent with: extra_body can
        # override the configured one, and the usage record must name the
        # model the server was asked for, not the profile's default (#297).
        sent_model = payload["model"]

        # Mint a per-call id pairing the observer request with its response,
        # and announce the call (summarized — counts, not payloads).
        request_id = uuid.uuid4().hex[:12]
        await self._fire_observer(
            "request",
            model=sent_model,
            request_id=request_id,
            message_count=len(messages),
            tool_count=len(tools) if tools else 0,
        )

        # On a bounded provider a keyed call is sent only while its key holds
        # a lease; the wait sits here, so the call's own timings measure the
        # HTTP work only. None means the call never touched a lease.
        lease_wait_ms: float | None = None
        async with contextlib.AsyncExitStack() as leased:
            lease_key = attribution.get("lease_key")
            if self.leases is not None and lease_key:
                waited_from = time.monotonic()
                try:
                    wait_s = await leased.enter_async_context(
                        self.leases.call(lease_key, dict(attribution))
                    )
                except Exception as exc:
                    # Shutdown while waiting: still exactly one response callback.
                    await self._fire_observer(
                        "response",
                        model=sent_model,
                        request_id=request_id,
                        usage=None,
                        latency_ms=0.0,
                        error=str(exc),
                        timings=None,
                        started_at=time.time(),
                        total_ms=0.0,
                        attempts=0,
                        message_count=len(messages),
                        tool_count=len(tools) if tools else 0,
                        lease_wait_ms=(time.monotonic() - waited_from) * 1000,
                    )
                    raise
                lease_wait_ms = wait_s * 1000
            response, elapsed = await self._post_with_retries(
                "/chat/completions", payload, request_id, label="chat completion",
                message_count=len(messages),
                tool_count=len(tools) if tools else 0,
                lease_wait_ms=lease_wait_ms,
            )

        usage = response.get("usage", {})
        choices = response.get("choices")
        logger.info(
            "chat completion returned",
            extra={
                "model": sent_model,
                "latency_ms": round(elapsed * 1000, 1),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            },
        )

        # A completion the server cut at its token limit arrives as an ordinary
        # reply: the text simply stops, and nothing here read the field that
        # says so, so half a sentence could be delivered with no line in the
        # log (#1429). Record it and warn once per call, for every caller.
        finish_reason = None
        if choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason")
            if finish_reason is not None:
                response["finish_reason"] = finish_reason
            if finish_reason not in (None, "stop"):
                channel_id = get_attribution().get("channel_id") or "(none)"
                logger.warning(
                    "reply on channel %s from model %s finished with "
                    "finish_reason=%r, so its text may be incomplete "
                    "(completion_tokens=%s)",
                    channel_id, sent_model, finish_reason,
                    usage.get("completion_tokens"),
                    extra={"channel": channel_id},
                )

        # Raw mode: split the reply's reasoning out and flag a cut-off at the
        # response's top level, so the flag is never persisted or sent back.
        if raw and choices and isinstance(choices[0].get("message"), dict):
            message = choices[0]["message"]
            # Keep the completion as received, for the warnings below.
            raw_content = message["content"]
            if split_raw_reasoning(message):
                response["reasoning_unfinished"] = True
                # Logged here rather than by the caller: forks, subagents,
                # compaction and cognition stages all reach the model through
                # this method, and a flag only the foreground turn inspected left
                # every other cut-off unrecorded (#381, PRD §3.10).
                channel_id = get_attribution().get("channel_id") or "(none)"
                logger.warning(
                    "reply on channel %s from model %s was cut off "
                    "mid-reasoning; full raw completion: %r",
                    channel_id, sent_model, raw_content,
                    extra={"channel": channel_id},
                )
            # A reply that reopens reasoning after its answer is cut at the
            # second block and flagged; the tail survives only in the log.
            if cut_reopened_reasoning(message) is not None:
                response["reasoning_reopened"] = True
                channel_id = get_attribution().get("channel_id") or "(none)"
                logger.warning(
                    "reply on channel %s from model %s reopened reasoning "
                    "after its answer and was cut at the second block; "
                    "full raw completion: %r",
                    channel_id, sent_model, raw_content,
                    extra={"channel": channel_id},
                )

        return response

    async def embed(
        self, texts: list[str], kind: str
    ) -> list[list[float]]:
        """POST {base_url}/embeddings (OpenAI-compatible).

        Args:
            texts: Input strings to embed.
            kind: Embedding kind — 'document' prepends document_prefix,
                  'query' prepends query_prefix. Unknown values raise ValueError.

        Returns one vector per input text, in order. Raises on terminal
        failure — callers own their degradation (bootstrap-mapping §3.1).
        """
        if self.session is None:
            raise RuntimeError("LLMClient.start() must be called before embed()")

        if kind == "document":
            prefix = self.document_prefix
        elif kind == "query":
            prefix = self.query_prefix
        else:
            raise ValueError(
                f"embed kind must be 'document' or 'query', got {kind!r}"
            )
        if prefix:
            texts = [prefix + t for t in texts]

        payload = {"model": self.model, "input": texts}

        # One observer request/response pair per embed call, same as chat().
        request_id = uuid.uuid4().hex[:12]
        await self._fire_observer(
            "request",
            model=self.model,
            request_id=request_id,
            message_count=len(texts),
            tool_count=0,
        )

        response, elapsed = await self._post_with_retries(
            "/embeddings", payload, request_id, label="embeddings",
            message_count=len(texts),
            tool_count=0,
            lease_wait_ms=None,
        )

        # Unpack one vector per input, honoring the index field when the
        # provider supplies it (the order is not guaranteed by every server).
        data = sorted(response["data"], key=lambda d: d.get("index", 0))
        vectors = [d["embedding"] for d in data]

        logger.info(
            "embeddings returned",
            extra={
                "model": self.model,
                "latency_ms": round(elapsed * 1000, 1),
                "input_count": len(texts),
                "vector_count": len(vectors),
            },
        )
        return vectors

    async def _post_with_retries(
        self, path: str, payload: dict, request_id: str, label: str,
        message_count: int, tool_count: int, lease_wait_ms: float | None,
    ) -> tuple[dict, float]:
        """POST with transient-error retries; shared by chat() and embed().

        Fires exactly one observer ``response`` callback per call — with
        usage on success, with the error string on terminal failure. The
        callback names ``payload["model"]``, the model actually sent (#297),
        and passes llama-server's ``timings`` (cache hits) through verbatim.

        ``lease_wait_ms`` is the call's wait for a lease (None when unleased),
        passed through to the response callback.

        Returns:
            (parsed JSON response, elapsed seconds of the final attempt).
        """
        # Call-level timing for the observer: wall-clock start for the
        # interval, and a monotonic start spanning every attempt and sleep.
        started_at = time.time()
        call_start = time.monotonic()
        start = time.monotonic()
        # The model this request asks for; chat() may have overridden the
        # configured one through extra_body.
        sent_model = payload.get("model", self.model)
        # Transient-error attempts, and the separate not-loaded wait budget.
        attempt = 0
        not_loaded_attempt = 0
        not_loaded_waited = 0.0
        try:
            while True:
                try:
                    start = time.monotonic()
                    async with self.session.post(
                        f"{self.base_url}{path}",
                        json=payload,
                        timeout=self.timeout,
                    ) as resp:
                        if (
                            resp.status in TRANSIENT_STATUS_CODES
                            and attempt < self.max_retries
                        ):
                            retry_after = resp.headers.get("Retry-After")
                            delay = self._retry_delay(attempt, retry_after)
                            logger.warning(
                                "transient LLM error, retrying",
                                extra={
                                    "status": resp.status,
                                    "attempt": attempt + 1,
                                    "delay": delay,
                                },
                            )
                            await asyncio.sleep(delay)
                            attempt += 1
                            continue

                        error_body = ""
                        if resp.status >= 400:
                            # raise_for_status() releases the connection; read
                            # the body first or lose it.
                            error_body = (await resp.text())[:ERROR_BODY_CHARS]

                        # Model unloaded on a router (GitHub issue #55): it may
                        # be swapped back shortly, so wait and retry within
                        # model_not_loaded_wait, clamping the last sleep.
                        remaining = self.model_not_loaded_wait - not_loaded_waited
                        if _body_says_not_loaded(resp.status, error_body) and remaining > 0:
                            delay = min(
                                max(self._retry_delay(not_loaded_attempt), MODEL_NOT_LOADED_MIN_DELAY),
                                remaining,
                            )
                            logger.warning(
                                "LLM model not loaded, waiting",
                                extra={
                                    "model": sent_model,
                                    "attempt": not_loaded_attempt + 1,
                                    "delay": delay,
                                },
                            )
                            await asyncio.sleep(delay)
                            not_loaded_waited += delay
                            not_loaded_attempt += 1
                            continue

                        try:
                            resp.raise_for_status()
                            response = await resp.json()
                        except aiohttp.ClientResponseError as exc:
                            logger.error(
                                "%s failed", label,
                                extra={"status": resp.status, "body": error_body},
                            )
                            # A 2xx with an unparseable body (ContentTypeError)
                            # is not an HTTP failure; propagate it unchanged.
                            if resp.status < 400:
                                raise
                            # Name the model this request asked for: extra_body
                            # can override the client's configured model.
                            raise LLMHTTPError(
                                exc, body=error_body, model=sent_model
                            ) from exc

                except (aiohttp.ClientConnectionError, asyncio.TimeoutError) as exc:
                    if attempt < self.max_retries:
                        delay = self._retry_delay(attempt)
                        logger.warning(
                            "transient LLM connection error, retrying",
                            extra={
                                "error": str(exc),
                                "attempt": attempt + 1,
                                "delay": delay,
                            },
                        )
                        await asyncio.sleep(delay)
                        attempt += 1
                        continue
                    raise

                break  # success
        except Exception as exc:
            # Terminal (non-retried) failure about to propagate: fire the
            # single response callback with the error before re-raising.
            await self._fire_observer(
                "response",
                model=sent_model,
                request_id=request_id,
                usage=None,
                latency_ms=(time.monotonic() - start) * 1000,
                error=str(exc),
                timings=None,
                started_at=started_at,
                total_ms=(time.monotonic() - call_start) * 1000,
                attempts=attempt + not_loaded_attempt + 1,
                message_count=message_count,
                tool_count=tool_count,
                lease_wait_ms=lease_wait_ms,
            )
            raise

        elapsed = time.monotonic() - start

        # Success: fire the single response callback with usage and
        # llama-server's timings verbatim (None when the API omitted them)
        # and the already-computed latency.
        await self._fire_observer(
            "response",
            model=sent_model,
            request_id=request_id,
            usage=response.get("usage"),
            latency_ms=elapsed * 1000,
            error=None,
            timings=response.get("timings"),
            started_at=started_at,
            total_ms=(time.monotonic() - call_start) * 1000,
            attempts=attempt + not_loaded_attempt + 1,
            message_count=message_count,
            tool_count=tool_count,
            lease_wait_ms=lease_wait_ms,
        )

        return response, elapsed
