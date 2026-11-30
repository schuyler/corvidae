"""Skip marker for tests that need the optional ``acp`` extra (#1281).

Without the extra, importing the ACP transport raises ``ModuleNotFoundError``,
which reads as a code regression rather than an environment gap. Keyed on the
import the transport itself needs, so it cannot disagree with reality: if
``import acp`` works, the tests run.

The reason line comes from `tests/_optional_extras.py`'s table (#1348): it names
the extra and the command that installs it, like every other skip in the tree.
Routing through the table keeps the distinction this file was written for, which
the shared probe implements — only a `ModuleNotFoundError` naming `acp` means
"not installed"; a present-but-broken acp raises for one of *its* imports and is
re-raised, never reported as a missing extra.
"""

from __future__ import annotations

from _optional_extras import requires_extra

#: Skip marker for the five files whose tests need the ACP transport.
requires_acp = requires_extra("acp")
