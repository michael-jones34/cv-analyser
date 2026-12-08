# cv-analyser

## A. Quick Setup

Clone the repository and navigate to its root directory before following these
instructions.

### Prerequisites
- Docker with Compose v2 (Docker Desktop includes both), running Linux containers.
- An OpenAI API key.
- Ports 3000 and 8000 free: stop any local development servers first.

The repository includes one sample CV and three sample job descriptions. The
application uses the sample CV to demonstrate job matching and the conversational
assistant.

### Configure
Create `backend/.env` from the example and set `OPENAI_API_KEY`:

```bash
cp backend/.env.example backend/.env
```

The API key is supplied to the backend container as an environment variable at
startup. It is not included in the Docker image. The frontend needs no configuration.

### Start
From the repository root:

```bash
docker compose up --build -d
```

- Application: <http://localhost:3000>
- API documentation: <http://localhost:8000/docs>

Open the application at `localhost`, not `127.0.0.1`: the API accepts browser
requests only from `http://localhost:3000`. Both ports are reachable from this
machine only.

The first start indexes the documents, which makes a few OpenAI embedding calls.
Check the result with `docker compose logs backend`; each document should show
`indexed` or `skipped`. A line showing `error` (for example, a rejected key) means that document is not searchable: fix the cause and run `docker compose restart backend`.

The backend requires a valid OpenAI API key for both document indexing and
conversational functionality. Check that both containers are running with:

```bash
docker compose ps
```

### Stop

```bash
docker compose down
```

### Chroma persistence
The vector database is stored in the named volume `cv-analyser_chroma_data`. It
survives restarts, `docker compose down` and image rebuilds, so unchanged documents
are not indexed again.

To remove the persistent data and force a fresh index on the next startup:

```bash
docker compose down --volumes
```

The container database is separate from the `chroma_db/` folder used when running
without Docker.

### Rebuild after changes

```bash
docker compose up --build -d
```

This applies changes to application code, dependencies and the files in
`documents/`, which are all copied into the images. After editing only
`backend/.env`, `docker compose up -d` is enough.

## B. Architecture

```mermaid
flowchart TB
 subgraph Documents["Document Repository"]
        CV["CV (Markdown)"]
        JD["Job Descriptions (Markdown)"]
  end
 subgraph Backend["Backend — Python / FastAPI"]
        IDX["Document Loading"]
        CHUNK["Chunking"]
        EMBED["OpenAI Embeddings"]
        MATCH["Semantic Matching and Ranking"]
        CHAT["Conversation Management"]
        CONTEXT["Load Full CV and Selected JD"]
  end
 subgraph Storage["Vector Storage"]
        CHROMA[("ChromaDB<br>Persistent Vector Store")]
  end
 subgraph External["OpenAI API"]
        API_EMBED["Embedding Model<br>text-embedding-3-small"]
        API_CHAT["Chat Model<br>GPT-6 Luna"]
  end
 subgraph Frontend["Frontend — Next.js"]
        UI["Web Application"]
        SHORTLIST["Display Ranked Job Shortlist"]
        CHAT_UI["Conversational Interface"]
  end
    CV --> IDX
    JD --> IDX
    IDX --> CHUNK
    CHUNK --> EMBED
    EMBED --> API_EMBED & CHROMA
    API_EMBED --> EMBED
    CHROMA --> MATCH
    MATCH --> SHORTLIST
    UI --> SHORTLIST
    SHORTLIST --> CHAT_UI
    CHAT_UI --> CHAT
    CHAT --> CONTEXT & CHAT_UI
    CV -.-> CONTEXT
    JD -.-> CONTEXT
    CONTEXT --> API_CHAT
    API_CHAT --> CHAT
```

## C. Productionisation

## D. RAG/LLM Approach

## E. Techical Decisions

## F. Engineering Standards

## G. AI Tools

## H. Known Limitations and Planned Extensions