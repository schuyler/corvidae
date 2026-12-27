"""Which tools count as read-only (#1190).

Critique's after-the-exchange run may dispatch a tool only when the
registering plugin declared it read-only (``reads_only = True`` on the
function); tests/cognition/test_critique_tool_rounds.py drives that run.
"""


def test_declares_read_only_is_true_only_for_exactly_true():
    """Only the exact ``True`` declaration counts; absent or truthy does not."""
    from corvidae.tool import declares_read_only

    async def plain():
        return ""

    async def yes():
        return ""

    yes.reads_only = True

    async def truthy():
        return ""

    truthy.reads_only = 1

    assert declares_read_only(plain) is False
    assert declares_read_only(yes) is True
    assert declares_read_only(truthy) is False


def test_mcp_tool_is_never_declared_read_only():
    """The MCP client builds tools without the read-only declaration."""
    from unittest.mock import MagicMock

    from corvidae.mcp_client import _make_tool, _McpServerState
    from corvidae.tool import declares_read_only

    # A minimal server state and MCP tool definition, as test_mcp_client does.
    server = _McpServerState(
        name="fs", session=MagicMock(), prefix="fs", timeout_seconds=30.0, mcp_tools=[]
    )
    mcp_tool = MagicMock()
    mcp_tool.name = "search"
    mcp_tool.description = ""
    mcp_tool.input_schema = {"type": "object", "properties": {}}

    tool = _make_tool(server, mcp_tool)

    assert declares_read_only(tool.fn) is False
