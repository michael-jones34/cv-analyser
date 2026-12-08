# cv-analyser — Development Guide

## Project layout
- `documents/cvs/`, `documents/job_descriptions/` — source Markdown files
- `backend/app/` — FastAPI application (`main.py`) and its modules
- `backend/tests/` — pytest suites
- `backend/scripts/smoke_test.py` — manual check of indexing and retrieval (see Tests)
- `frontend/` — Next.js / React single-page interface
- `chroma_db/` — Chroma persistent storage (gitignored)

## Running locally

```bash
# Backend (port 8000) — run from backend/
uv sync
uv run uvicorn app.main:app --reload --port 8000

# Frontend (port 3000) — run from frontend/
npm ci
npm run dev
```

Or run both with Docker Compose (`compose.yaml`; see README.md). Never run
`docker compose config` without `--quiet`: it prints the API key.

## Frontend
Next.js 16.5.0 (App Router), React, TypeScript. Requires Node 20.9 or later. Read
`frontend/AGENTS.md` before writing frontend code.

```text
frontend/src/app/          layout, page, globals.css
frontend/src/components/   UI components, each with its .module.css
frontend/src/lib/          backend API calls (lib/api.ts)
frontend/src/types/        shared types (types/index.ts)
```

```bash
# From frontend/
npm run lint
npm run typecheck         # next typegen, then tsc --noEmit
npm run build
```

- Plain CSS and CSS Modules. No Tailwind, UI framework, React Compiler or Cache Components.
- Conversation state lives in `components/useConversation.ts`. Its first history entry is a
  hidden analysis prompt: sent with every request, never displayed.
- Page load calls `/shortlist` only. `/chat` is called only from a user action, never from
  an effect: opening or refreshing the page must not use model credits.
- Landing and analysis are two views of one page. Returning to the shortlist keeps the
  conversation; reopening the same role does not request a new analysis.
- Replies and source documents are rendered with `react-markdown`, without raw HTML or
  images. Dialogs use `components/Modal.tsx`.
- The CV is fixed to `cvs/daniel_mercer_cv`; job titles are derived from document IDs.
- Use npm and commit `package-lock.json`.
- The browser calls FastAPI directly. The backend allows only the `http://localhost:3000`
  origin, so other hosts or ports fail CORS.
- Copy `frontend/.env.example` to `frontend/.env.local`. `NEXT_PUBLIC_API_URL` is fixed at
  build time and public.

## Environment
Copy `backend/.env.example` to `backend/.env` and set `OPENAI_API_KEY`.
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
uvx ruff check .          # lint (ruff is not a project dependency)
```

No test calls OpenAI: embeddings and model responses are mocked. API tests use
`create_app(lifespan=None)` plus dependency overrides, so startup indexing does not run.
Dependency overrides alone do not skip lifespan code.

### Smoke script (manual, not part of the tests)

```bash
# From backend/
uv run python -m scripts.smoke_test
```

It checks indexing, embedding and retrieval, not the HTTP API or the conversation. It uses
the configured Chroma database, which indexing can modify, and makes real OpenAI embedding
calls. Run it as a module: running the file directly cannot import `app`.

## Indexing
Documents are indexed at application startup. `indexing.py` computes SHA-256 hashes of the
source Markdown files and compares them against `chroma_db/.doc_hashes.json`. Only changed
or new documents are re-indexed. Restart after adding or editing documents. To force a full
re-index, delete `chroma_db/` and restart.

A change to the chunking settings, embedding model or collection name re-indexes everything.
A document's new chunks are embedded and written before its leftover chunks are removed. If
chunking or embedding fails, its previous chunks are kept; a failure while writing or
removing can leave a mix of old and new chunks. Either way the error is logged, the stored
hash is not updated and the document is re-indexed at the next start.

## API
- `POST /shortlist` — `{cv_document_id}` → `{cv_chunks, rankings}`: ranked job
  descriptions, each with a `breakdown` of one entry per CV chunk (`match` is null and
  `contribution` 0 when nothing was retrieved). Contributions ÷ chunk count = `score`.
- `POST /chat` — `{cv_document_id, jd_document_id, messages}` → `{reply}`.

- `GET /documents?document_id=…` → `{document_id, title, content}`: the original Markdown.

Document IDs look like `cvs/daniel_mercer_cv` (no `documents/` prefix or extension).

## Key design decisions
- **Full documents in context**: chat sends the whole CV and one JD. Chunks and embeddings
  are used for shortlisting only; chat has no retrieval tool.
- **Responses API, called directly**: no agent framework and no streaming. The model is
  `Settings.chat_model`.
- **Stateless backend**: the client sends the full user/assistant text history on every
  request. Requests use `store=False`. Encrypted reasoning items are not carried between
  turns; assistant history is sent with `phase: "final_answer"`.
- **Input order**: `input` holds a `developer` message with the behavioural instructions,
  then a `user` message with the documents, then the conversation history. The top-level
  `instructions` parameter is not used. Clients can send only `user` and `assistant` roles.
- **Documents are untrusted data**: the CV and JD are delimited and kept out of the
  `developer` message. IDs are looked up among discovered files, never used as paths.
- **Single Chroma collection**: CV and JD chunks share the `"documents"` collection,
  distinguished by `document_type` and `document_id` metadata. Cosine distance
  (`hnsw:space: "cosine"`); lower distance means more similar.
- **Shortlist score**: a similarity ranking, not a suitability percentage.
- **Hash-based change detection**: avoids stale embeddings without a full re-index on
  every startup.

## Out of scope for the MVP
Streaming, a conversation retrieval tool, agent frameworks, requirement extraction,
authentication, a database and server-side conversation storage. Discuss before adding.

## Assistant behaviour
The assistant helps the user understand their fit for a role, identify relevant experience
and gaps, and prepare for interviews. It must never present invented content as though it
came from the documents. The prompt is `INSTRUCTIONS` in `app/conversation.py`.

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
