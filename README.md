# README

A prototype career intelligence assistant that uses semantic matching to rank job opportunities against a candidate's CV, with an LLM-powered conversational assistant to support role evaluation and application preparation.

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
`indexed` or `skipped`. A line showing `error` (for example, a rejected key) means that document is not searchable: fix the cause and recreate the backend container with `docker compose up -d backend`.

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

The application is currently a locally hosted MVP using synthetic data. The following changes would be needed to support real users and a larger deployment.

### C.1. Security, privacy and access control

- Introduce authentication and backend-enforced access controls so users can only access their own documents and conversations.
- Add rate limiting, request size limits and per-user spending budgets to control abuse and API costs.
- Implement appropriate data retention and deletion policies, encryption at rest and clear disclosure of how personal data is processed by external AI services.
- Treat uploaded documents as untrusted input. Further prompt injection testing and output validation would be needed, particularly if users can upload their own job descriptions.

### C.2. Scalable architecture and document processing

- Move documents out of the application images and into persistent object storage, with document uploads handled through the API.
- Introduce background workers and a job queue for document extraction, chunking and embedding generation, rather than indexing documents at application startup.
- Replace the current local ChromaDB instance with shared vector storage that can be accessed by multiple backend instances.
- Consider horizontal scaling of the backend behind a load balancer.

One option worth evaluating is **Supabase**, which I have some previous experience using. Its Postgres database supports vector search through `pgvector`, and it also provides authentication and object storage. This could reduce the number of separate services required, although I would compare it against a dedicated vector database based on performance, requirements and cost.

### C.3. LLM quality and evaluation

- Build evaluation datasets to assess job matching and ranking quality across a representative range of CVs and job descriptions.
- Evaluate conversational responses for factual accuracy, relevance and grounding in the source documents.
- Introduce regression tests for changes to prompts, models and document processing.
- Consider verifying supporting quotations against the original documents and make clear that generated assessments are advisory.

### C.4. Monitoring and reliability

Introduce centralised logging and monitoring for API performance, errors, indexing failures, external API availability, token usage and costs. Add dedicated health checks, appropriate error handling and retry mechanisms, alongside regular backups and tested recovery procedures. Logs should avoid storing sensitive document contents.

### C.5. Deployment and infrastructure

Move from local Docker Compose deployment to managed cloud hosting. This would involve environment-specific configuration, TLS, a secrets manager for API keys, and appropriate frontend and backend hosting. I'd also introduce CI/CD to automate testing and deployment, and infrastructure as code to manage cloud resources consistently.

### C.6. Cost management

Monitor embedding and conversational API usage, introduce token and spending limits, and consider model selection and context management to control costs. The current approach sends the full CV and selected job description on every chat turn; this is straightforward for the MVP, but selective retrieval or other context-management approaches could become worthwhile as usage and document sizes increase.

## D. RAG/LLM Approach

My approach to the use of RAG, vector retrieval and LLMs evolved throughout the development process. Initially I had planned to do a more involved requirements extraction from a single job description and use RAG to match CV experience with these requirements which could be provided as context to the LLM. But as I progressed through the process, this seemed to be an overengineered solution. 

To me there seemed to be two key features for this product: finding a well matched job to the profile, and being able to answer questions about fit and application preparation having identified the best role. The first feature is ideally suited to vector similarity matching. It goes beyond simple filters and keyword matching by identifying semantic similarities between the CV and job description that might not be apparent from matching keywords alone. Then once a role is chosen based on similarity, the simplest option is to provide an LLM with both the CV and job description in its initial context and continue a conversation from there. The total amount of information provided would be tiny compared with the LLM's available context, and it cuts out the complexity involved with a potential RAG tool. I did consider implementing an agent which could choose to use RAG lookup as the conversation increases in length, but I think testing would be required first to determine how long people tend to use the assistant for, how long conversations become and whether the LLM responses lose coherence. The agent would be a relatively simple addition if needed.

In terms of model choices, I have not experimented with different options but just stuck with either something I have used before or a simple, cheap choice for testing. Hence for the embedding model I used OpenAI's text-embedding-3-small and for the chat LLM I used GPT-6 Luna. Total API costs in testing were less than $0.01 and GPT-6 Luna was still able to provide quite detailed analysis of the suitability for each role. Further testing should certainly be carried out for productionisation along with more robust evaluations of the performance of both the embedding and chat models. For the vector database I used ChromaDB because its local persistent client was straightforward to integrate and sufficient for the scale of this application. I didn't use an orchestration framework such as LangChain or LlamaIndex, as the relatively simple workflow didn't justify the additional abstraction.

## E. Technical Decisions

### E.1. Job matching and scoring

The matching mechanism was one of the most important design decisions and it is currently implemented as follows:

1. The CVs and job descriptions are split into chunks. Chunks start at a heading of any level and finish either at the maximum character length (800) or at the end of a headed section, whichever comes first (there is 100 character overlap between chunks within a headed section).
3. Chunks are passed through text-embedding-3-small to obtain vector embeddings which are stored in the ChromaDB.
4. For each CV chunk, similarity scores are determined against every chunk for all of the stored job descriptions using cosine similarity (calculated as 1 - cosine distance)
5. The five highest-scoring job-description chunks are identified. For each job description represented in this group, the similarity score for the best matched chunk is used as the match score for that CV chunk. If no chunks from a given job description appear in the top five, it receives a score of zero for that CV chunk.
7. The similarity scores for each CV chunk that make it through the above top five process are summed and then divided by the number of CV chunks to give an overall match score.
8. Job descriptions are then ranked based on the overall match score.

It is recognised that this method imposes quite a harsh penalty for lower similarity scores (which are clipped to zero if outside of the top five matches), and that adding or removing job descriptions could lead to different match scores, but that is intentional. It is meant to show a strong match relative to other jobs. This method would need to be tested and modified for a scaled implementation. It would also be interesting to run the match in the opposite direction i.e. job description to CV.

### E.2. Document ingestion, processing and indexing

User-facing document ingestion is explicitly omitted from this MVP as from experience I know that this can be a messy and time consuming process, implementation of this feature is a planned extension as noted in Section H. I instead synthetically created the CV and job descriptions and stored them as Markdown files. I chose Markdown as the document format because it is straightforward to work with and preserves useful structure through headings, and LLMs generally work well with Markdown formatted text. Chunking follows the heading hierarchy, keeping related content together where possible, rather than splitting documents at arbitrary fixed intervals. The overlap between chunks helps preserve context where longer sections need to be split.

Document IDs and metadata are retained in the vector store so that chunks can be associated with their original documents and filtered by document type or ID. Document hashes and indexing configuration fingerprints are also used to avoid unnecessarily reprocessing unchanged documents, while ensuring that changes to the documents or indexing configuration trigger reindexing.

### E.3. Backend and API

I used Python for the backend because it is a language I know well and it has good support for the document processing, embedding and vector database libraries used in the project. Although the backend could also have been implemented in TypeScript, there was little benefit in introducing a less familiar stack.

FastAPI provides a straightforward way to expose the backend functionality through an API for the Next.js frontend. This keeps document processing, matching and LLM interaction on the backend, while allowing the frontend to focus on displaying results and managing the user interaction.

## F. Engineering Standards

I aimed to follow established engineering practices while keeping the implementation proportionate to the scope of the MVP.

### F.1. Code quality and maintainability

- Kept the backend and frontend separate, with a clear division between API functionality, business logic and user interface.
- Used type annotations in Python and TypeScript to improve clarity and catch errors during development.
- Used Ruff for Python linting and ESLint for frontend linting.
- Kept configuration and environment-specific values separate from application code, with an example environment file provided for setup.
- Used consistent document IDs and metadata, and added document hashing and indexing fingerprints to avoid unnecessary reprocessing.

### F.2. Testing and validation

- Added automated backend tests covering document processing, indexing, matching and API functionality.
- Used the frontend's linting and TypeScript checks, alongside a production build, to catch potential issues.
- Tested the application using Docker Compose, including initial indexing, persistence across restarts and communication between the frontend and backend.
- Carried out a code review to identify potential defects and areas for improvement.

The backend test suite passed with 138 tests, and the frontend linting, type checking and production build completed successfully. The application was also manually checked after deployment through Docker Compose.

### F.3. Security and deployment practices

- Kept API keys outside the source code and supplied them through environment variables.
- Used Docker containers with non-root users and a multi-stage frontend build.
- Bound application ports to localhost for the local demonstration, rather than exposing them on all network interfaces.
- Used a persistent Docker volume for the ChromaDB data so that indexing results survive container restarts.

### F.4. Areas not covered

Given the time and scope of the assessment, I did not implement a CI/CD pipeline, automated browser-based end-to-end tests, formal test coverage targets or production-grade monitoring. Authentication, user-level access controls and more comprehensive security testing would also be required before handling real user documents. These would be priorities for a more mature application.

## G. AI Tools

I followed my standard process for AI-assisted development on this task. This involves consulting ChatGPT (on the free plan) on the task itself, sounding out ideas, asking for feedback and converging on a project plan. Having developed the plan and the requirements, I then involve a coding agent, in this case Claude Code. For each stage of the development process I will discuss what I want to be achieved with ChatGPT, and ask it to create a planning prompt for Claude Code. Claude Code is generally asked to inspect the current implementation and provide a proposed method for the next increment of development. I read that proposal and pass it back to ChatGPT with any comments I have. Once any areas of uncertainty or corrections to the plan have been addressed, I ask ChatGPT to create an implementation prompt which I then pass back to Claude Code. Every implementation prompt defines the scope of the task, what should and should not be touched, what types of testing are expected, and to produce a brief summary of changes made. This summary is then passed back to ChatGPT again to check that the implementation appears as expected. I then carry out any necessary manual testing, note areas which I want to be improved or changed, those small changes are made either by a simple prompt to Claude Code or manual amendments, and that stage is then committed. 

I find this to be a very effective workflow. The consultation with ChatGPT gives me a guide in areas that I am less familiar with, and also provides an efficient method for creating robust and comprehensive prompts which can be fed into a coding agent. I also like using two different AI providers as one may catch something the other hasn't realised, and it means that usage quota is not used up on the paid Claude Code plan purely for discussing the implementation and planning the project (although in this case only 14% of my weekly Claude Code quota was used for the entire project). Claude Sonnet 5.5 on medium effort was used for all of the incremental implementation stages, with a final full code review performed by Claude Opus 5.5 on high effort in a fresh conversation. It would be interesting to see how different the overall usage would have been if Opus 5.5 had been used for all tasks, but Sonnet 5.5 seemed to perform well as the final code review only identified a small number of improvements, none considered critical.

## H. Known Limitations and Planned Extensions

- **Implement document ingestion**: Add the ability for users to upload and manage their own CVs and job descriptions, rather than relying on the sample documents included with the application.

- **Scale and evaluate job matching**: The current implementation only covers a single CV and three job descriptions, although I believe the architecture provides a reasonable foundation for scaling this up. The matching mechanism would need more extensive testing with hundreds or thousands of job descriptions, including investigation of how well the rankings reflect actual suitability.

- **Improve the chunking strategy**
  - Omit heading / boilerplate chunks, potentially based on classifiers or other programmatic methods.
  - Smarter identification of chunk boundaries to avoid creating unnecessary extra small chunks that can then add extra chunks which influence the scoring mechanism.
  - Investigate maintaining a more consistent number of chunks across job descriptions, so that longer documents do not have a disproportionate influence on the scoring mechanism simply because they provide more opportunities for matches.

- **Further evaluate the need for RAG and agent functionality**: Scaling up the implementation and longer conversations or larger documents may make these worthy of consideration, I would only add them if a clear need or opportunity for improvement arose.

- **Expand the frontend**: Add further pages, including a dedicated landing page rather than taking users directly to the main application.

- **Build persistent user context**: Develop a user profile that can retain relevant information between conversations.

- **Introduce application management features**: Add tools for scheduling reminders about job applications, maintaining to-do lists and building action plans to help users manage the application process.

- **Improve production readiness**: If moving beyond a demonstration, implement the security, access controls, monitoring and deployment improvements outlined in Section C, alongside support for multiple users and their documents.
