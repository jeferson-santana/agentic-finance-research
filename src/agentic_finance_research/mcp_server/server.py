"""MCP server exposing the RAG retrieval layer as tools any MCP client can call."""

from pathlib import Path

from mcp.server import MCPServer

from agentic_finance_research.rag.ingestion import ingest
from agentic_finance_research.rag.retrieval import search

mcp = MCPServer("finance-research")


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENT_PATH = PROJECT_ROOT / "data" / "raw" / "sample_10k.txt"

_index = None
_chunks = None


def _get_index():
    """Build the FAISS index on first use, then reuse it for every later call."""
    global _index, _chunks
    if _index is None:
        _index, _chunks = ingest(str(DOCUMENT_PATH))
    return _index, _chunks


@mcp.tool()
def search_filings(query: str, top_k: int = 3) -> list[dict]:
    """Search the company's annual report (10-K) for passages relevant to a question.

    Use this for questions about revenue, profit, expenses, debt, cash, or market risks.
    Returns the most relevant passages, ranked, each with its text and a distance score
    (lower distance means a closer match).
    """
    index, chunks = _get_index()
    return search(query, index, chunks, top_k)


if __name__ == "__main__":
    mcp.run()
