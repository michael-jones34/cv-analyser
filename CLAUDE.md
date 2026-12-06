# cv-analyser — Development Guide

## Project layout
- `documents/` — source Markdown files (cv.md, job_description.md)
- `backend/app/` — FastAPI application
- `backend/tests/` — pytest suites
- `frontend/src/` — Next.js / React application
- `chroma_db/` — Chroma persistent storage (gitignored)

## Running locally

```bash
# Backend (port 8000) — run from backend/
uv sync
uv run uvicorn app.main:app --reload --port 8000

# Frontend (port 3000) — run from frontend/
npm install
npm run dev
```

## Environment
Copy `.env.example` to `backend/.env` and set `OPENAI_API_KEY`.
All config is read via `backend/app/config.py` (pydantic-settings).
Never hardcode secrets or commit `.env`.

## Dependency management (backend)
Use uv exclusively. Never use pip or requirements.txt.

```bash
uv add <package>          # add runtime dependency
uv add --dev <package>    # add dev dependency
uv sync                   # install / sync environment
```

Commit `uv.lock`. Do not commit `.venv/`.

## Tests

```bash
# From backend/
uv run pytest
uv run pytest -v
```

Tests use Chroma EphemeralClient (in-memory). No OpenAI calls — embeddings are mocked.

## Indexing
Documents are indexed at startup. `indexing.py` computes SHA-256 hashes of the source
Markdown files and compares them against `chroma_db/.doc_hashes.json`. Only changed or
new documents are re-indexed. To force a full re-index, delete `chroma_db/` and restart.
To re-index without restarting: `POST http://localhost:8000/index`

## Key design decisions
- **SSE over WebSockets**: unidirectional stream from backend to browser.
- **Stateless backend**: full conversation history is sent with every request.
- **Single Chroma collection**: both CV and JD chunks share `"documents"` collection;
  `source` metadata (`cv` / `job_description`) distinguishes them. Collection uses
  cosine distance (`hnsw:space: "cosine"`).
- **Distances, not scores**: Chroma returns distances. Lower = more similar. The debug
  panel labels these as "distance" and does not convert them.
- **OpenAI Agents SDK**: manages the tool-calling loop. `Runner.run_streamed()` +
  `stream_events()` drives the SSE generator.
- **Streaming separation**: `raw_response_event` / `ResponseTextDeltaEvent.delta` →
  user-facing chat tokens. `run_item_stream_event` → debug panel only.
- **Hash-based change detection**: `indexing.py` avoids stale embeddings when source
  documents are edited, without requiring a full re-index on every startup.

## Agent behaviour
The agent has access to a retrieval tool that searches the indexed CV and job description.
It should use the tool when answering questions that depend on specific evidence from those
documents — for example, what experience the candidate has, what a role requires, or how
the two compare. It may answer general questions, clarify a previous explanation, or discuss
concepts without retrieval when the source documents are not needed. It must never invent
or paraphrase content as though it came from the documents when it did not.

The system prompt should reflect this policy explicitly.

## Simplicity and scope discipline
- Prefer the simplest implementation that meets the current requirements.
- Prioritise working, understandable code over architectural sophistication.
- Do not introduce abstractions, design patterns, frameworks or dependencies
  without a concrete justification.
- Prefer straightforward functions and explicit data flow over unnecessary
  layers of indirection.
- Keep modules focused, but do not split small pieces of functionality into
  separate modules without a good reason.
- Avoid speculative features and premature optimisation.
- Do not implement functionality outside the agreed project scope without
  discussing it first.
- Make the smallest coherent change that solves the problem. Avoid unrelated
  refactoring.
- Do not add configuration options for behaviour that does not currently
  need to be configurable.
- When there are multiple viable approaches, prefer the simpler one unless
  the more complex approach provides a meaningful benefit.
- Explain significant architectural decisions and trade-offs, but do not
  over-document routine implementation details.
- Keep tests focused on meaningful behaviour and edge cases. Do not add
  unnecessary tests that merely duplicate implementation details.

## Conventions
- Backend: Python 3.12+. Type annotations on all public functions. Use `logging`, not `print`.
- Frontend: TypeScript strict mode. No `any`. All API types in `src/types/index.ts`.
- Keep the dependency list minimal. Justify any new addition before adding it.
