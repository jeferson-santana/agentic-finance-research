# agentic-finance-research

[![CI](https://github.com/jeferson-santana/agentic-finance-research/actions/workflows/ci.yml/badge.svg)](https://github.com/jeferson-santana/agentic-finance-research/actions/workflows/ci.yml)

An agentic AI research assistant for questions about company financials, grounded in annual reports (10-K filings).

## Why

Questions like *"How much long-term debt does the company carry?"* or *"What are its main foreign currency risks?"* have exact answers, and they're buried in long annual reports.

A plain chatbot answers from memory: it can be out of date, can't point to its source, and will confidently invent a figure. This project takes the opposite approach:

- **Retrieval first.** Find the relevant passages in the actual filing, then answer from them, with the source attached.
- **An agent, not a single prompt.** The model decides which tools to call (search the filing, look up data) and in what order.
- **Measured, not assumed.** An evaluation set checks that answers are grounded in the retrieved text and that numbers are correct.

## Architecture

```mermaid
flowchart LR
    U[User question] --> A[LangGraph agent]
    A -->|tool calls| M[MCP server]
    M --> R[RAG retrieval]
    R --> I[(FAISS index)]
    D[10-K filings] --> P[Ingestion: load, chunk, embed] --> I
    A --> E[Evaluation: groundedness, numeric accuracy]
    A --> G[Guardrails + tracing]
```

The RAG layer (ingestion and retrieval) and the MCP server are built and tested. Structured extraction, the agent, evaluation and guardrails are the next milestones; see [Status](#status).

## Status

- [x] Project setup: uv, Python 3.12, src layout, MIT licence
- [x] RAG ingestion: load, chunk, embed, index (FAISS)
- [x] RAG retrieval: semantic search over the index, ranked results with distance scores
- [x] Tests: pytest suite for ingestion and retrieval (happy path, error path, output contract)
- [x] CI: GitHub Actions runs ruff lint, format check and pytest on every push
- [x] MCP server: `search_filings` tool over the retrieval layer, tested through an in-memory MCP client
- [ ] Structured extraction: LLM fills a validated JSON schema (Pydantic) with key financial figures and their sources (next)
- [ ] LangGraph agent
- [ ] Evaluation set and scoring
- [ ] Guardrails
- [ ] Observability: tracing and cost

## Roadmap

1. **Structured extraction:** a local LLM (Ollama) reads retrieved passages and fills a Pydantic schema with key figures (revenue, net income, debt), each linked to its source chunk.
2. **LangGraph agent:** decides when to search the text and when to extract figures, and answers with citations.
3. **Evaluation:** a ground-truth question set, scored on retrieval hit rate, extraction accuracy against the SEC's official XBRL figures, and LLM-as-judge groundedness.
4. **Guardrails and observability:** PII and hallucination checks, Langfuse tracing with token and cost tracking.
5. **API and packaging:** FastAPI endpoint, Docker Compose, real 10-K ingestion from SEC EDGAR.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Run all commands from the repository root.

```bash
git clone https://github.com/jeferson-santana/agentic-finance-research.git
cd agentic-finance-research
uv sync

# Build the index from the sample filing
uv run python src/agentic_finance_research/rag/ingestion.py

# Ask three sample questions against it
uv run python src/agentic_finance_research/rag/retrieval.py

# Lint, format check and tests (the same checks CI runs)
uv run ruff check . && uv run ruff format --check .
uv run pytest -v
```

The first run downloads the `all-MiniLM-L6-v2` embedding model (about 90 MB) from Hugging Face; later runs use the local cache.

## Project structure

```
src/agentic_finance_research/
├── rag/            # ingestion.py (load, chunk, embed, index) and retrieval.py (search)
├── mcp_server/     # server.py: MCP server exposing the search_filings tool
├── agent/          # LangGraph agent (planned)
├── eval/           # evaluation harness (planned)
├── guardrails/     # PII and hallucination checks (planned)
├── api/            # FastAPI service (planned)
└── prompts/        # versioned prompt templates (planned)
tests/              # pytest suite
data/raw/           # sample 10-K excerpt used for development and tests
.github/workflows/  # CI: lint, format check, tests
```

## Tech stack

- **Python 3.12**, managed with **uv** (lockfile-pinned dependencies)
- **sentence-transformers** with `all-MiniLM-L6-v2` for embeddings (384 dimensions, runs locally)
- **FAISS** (`IndexFlatL2`) as the vector index
- **LangChain text splitters** (`RecursiveCharacterTextSplitter`) for chunking
- **MCP Python SDK** (v2, `MCPServer`) for the tool server, over stdio
- **pytest** for tests, **ruff** for linting and formatting
- **GitHub Actions** for CI

Planned components (LangGraph, Ollama, Langfuse, FastAPI) are listed in the [Roadmap](#roadmap).

## License

MIT