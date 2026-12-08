# cv-analyser

## Running with Docker

### Prerequisites
- Docker with Compose v2 (Docker Desktop includes both), running Linux containers.
- An OpenAI API key.
- Ports 3000 and 8000 free: stop any local development servers first.

### Configure
Create `backend/.env` from the example and set `OPENAI_API_KEY`:

```bash
cp backend/.env.example backend/.env
```

The key is passed to the backend container when it starts. It is not copied into
either image. The frontend needs no configuration.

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
`indexed` or `skipped`. A line showing `error` (for example, a rejected key) means
that document is not searchable: fix the cause and run `docker compose restart backend`.

### Stop

```bash
docker compose down
```

### Chroma persistence
The vector database is stored in the named volume `cv-analyser_chroma_data`. It
survives restarts, `docker compose down` and image rebuilds, so unchanged documents
are not indexed again.

To delete it and index from scratch:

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
