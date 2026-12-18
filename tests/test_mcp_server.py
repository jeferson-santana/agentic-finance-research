"""Tests for the MCP server, exercised through a real in-memory MCP client."""

import pytest
from mcp import Client

from agentic_finance_research.mcp_server.server import mcp


@pytest.fixture
def anyio_backend():
    """Run the async tests on Python's standard asyncio event loop."""
    return "asyncio"


@pytest.fixture
async def client():
    """Yield an MCP client connected in-memory to our server."""
    async with Client(mcp, raise_exceptions=True) as c:
        yield c


@pytest.mark.anyio
async def test_server_exposes_search_filings_tool(client):
    """Test that the server advertises search_filings with a description and input schema."""
    result = await client.list_tools()
    tools = {tool.name: tool for tool in result.tools}

    assert "search_filings" in tools
    assert "_get_index" not in tools

    tool = tools["search_filings"]
    assert tool.description
    assert "query" in tool.input_schema["properties"]


@pytest.mark.anyio
async def test_search_filings_returns_relevant_passages(client):
    """Test that calling search_filings through MCP returns passages relevant to the query."""
    result = await client.call_tool("search_filings", {"query": "What was the total revenue?"})

    assert not result.is_error

    text = " ".join(block.text for block in result.content if hasattr(block, "text"))
    assert "revenue" in text.lower()
