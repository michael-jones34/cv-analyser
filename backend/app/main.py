"""HTTP API: job shortlisting and conversation.

Run with: uv run uvicorn app.main:app --reload --port 8000
"""
import logging
import re
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import asdict
from typing import Annotated

from chromadb import Collection
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field, field_validator

from .config import Settings
from .conversation import (
    DocumentNotFoundError,
    Message,
    ReplyError,
    build_input,
    get_reply,
    load_document,
)
from .indexing import run_indexing
from .shortlisting import MatchDetail, build_shortlist
from .vector_store import get_collection, make_openai_embed_fn

logger = logging.getLogger(__name__)

FRONTEND_ORIGIN = "http://localhost:3000"
# Upper bound on history length, so a request cannot grow without limit.
MAX_MESSAGES = 40

Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]


class ShortlistRequest(BaseModel):
    cv_document_id: str


class CvChunk(BaseModel):
    chunk_id: str
    chunk_index: int
    section: str
    text: str


class Match(BaseModel):
    jd_chunk_id: str
    section: str
    text: str
    distance: float
    similarity: float


class BreakdownEntry(BaseModel):
    cv_chunk_id: str
    contribution: float  # the match's similarity, or 0 without a match
    match: Match | None


class Ranking(BaseModel):
    document_id: str
    score: float  # similarity used for ordering, not a suitability percentage
    breakdown: list[BreakdownEntry]  # one per CV chunk, in cv_chunks order


class ShortlistResponse(BaseModel):
    cv_chunks: list[CvChunk]
    rankings: list[Ranking]


class SourceDocument(BaseModel):
    document_id: str
    title: str
    content: str  # the whole Markdown file, not reassembled from chunks


class ChatRequest(BaseModel):
    cv_document_id: str
    jd_document_id: str
    messages: list[Message] = Field(min_length=1, max_length=MAX_MESSAGES)

    @field_validator("messages")
    @classmethod
    def last_message_is_from_user(cls, messages: list[Message]) -> list[Message]:
        if messages and messages[-1].role != "user":
            raise ValueError("the last message must have role 'user'")
        return messages


class ChatResponse(BaseModel):
    reply: str


@asynccontextmanager
async def index_on_startup(app: FastAPI) -> AsyncIterator[None]:
    """Create the shared resources and index new or changed documents."""
    settings = Settings()
    client = OpenAI(api_key=settings.openai_api_key)
    embed_fn = make_openai_embed_fn(client, settings.embedding_model)

    for document_id, outcome in run_indexing(settings, embed_fn).items():
        logger.info("Indexing %s: %s", document_id, outcome)

    app.state.settings = settings
    app.state.openai_client = client
    app.state.collection = get_collection(
        settings.chroma_path, settings.chroma_collection_name
    )
    yield


# Dependencies read what the lifespan created; tests override them.
def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_openai_client(request: Request) -> OpenAI:
    return request.app.state.openai_client


def get_document_collection(request: Request) -> Collection:
    return request.app.state.collection


def breakdown_for(
    cv_chunk_ids: list[str], matches: list[MatchDetail]
) -> list[BreakdownEntry]:
    """Pair every CV chunk with its match for one job, or with nothing."""
    by_cv_chunk = {match.cv_chunk_id: match for match in matches}
    breakdown = []
    for cv_chunk_id in cv_chunk_ids:
        found = by_cv_chunk.get(cv_chunk_id)
        breakdown.append(
            BreakdownEntry(
                cv_chunk_id=cv_chunk_id,
                contribution=found.similarity if found else 0.0,
                match=Match(
                    jd_chunk_id=found.jd_chunk_id,
                    section=found.jd_section,
                    text=found.jd_text,
                    distance=found.distance,
                    similarity=found.similarity,
                )
                if found
                else None,
            )
        )
    return breakdown


def document_title(document_id: str, content: str) -> str:
    """The document's first top-level heading, else its file name."""
    heading = re.search(r"^#[ \t]+(.+)$", content, re.MULTILINE)
    if heading is None:
        return document_id.split("/")[-1]
    return heading.group(1).removeprefix("Job Description:").strip()


router = APIRouter()


# Plain `def` endpoints: the Chroma and OpenAI calls block, so FastAPI runs
# these in its threadpool.
@router.post("/shortlist")
def shortlist(
    body: ShortlistRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    collection: Annotated[Collection, Depends(get_document_collection)],
) -> ShortlistResponse:
    try:
        # Loaded only to reject unknown IDs and non-CV documents.
        load_document(settings.documents_path, body.cv_document_id, "cv")
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    result = build_shortlist(collection, body.cv_document_id)
    cv_chunk_ids = [chunk.chunk_id for chunk in result.cv_chunks]
    return ShortlistResponse(
        cv_chunks=[CvChunk(**asdict(chunk)) for chunk in result.cv_chunks],
        rankings=[
            Ranking(
                document_id=entry.document_id,
                score=entry.score,
                breakdown=breakdown_for(cv_chunk_ids, entry.matches),
            )
            for entry in result.entries
        ],
    )


# A query parameter, because document IDs contain "/".
@router.get("/documents")
def source_document(
    document_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> SourceDocument:
    try:
        content = load_document(settings.documents_path, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SourceDocument(
        document_id=document_id,
        title=document_title(document_id, content),
        content=content,
    )


@router.post("/chat")
def chat(
    body: ChatRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[OpenAI, Depends(get_openai_client)],
) -> ChatResponse:
    try:
        cv_text = load_document(settings.documents_path, body.cv_document_id, "cv")
        jd_text = load_document(
            settings.documents_path, body.jd_document_id, "job_description"
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    input_items = build_input(cv_text, jd_text, body.messages)
    try:
        reply = get_reply(client, settings.chat_model, input_items)
    except (OpenAIError, ReplyError) as exc:
        # The cause is logged, not returned: API errors can include request details.
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=502, detail="Could not get a reply from the model"
        ) from exc
    return ChatResponse(reply=reply)


def create_app(lifespan: Lifespan | None = index_on_startup) -> FastAPI:
    """Build the application. Pass lifespan=None to skip startup work in tests."""
    app = FastAPI(title="Career Intelligence Assistant", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[FRONTEND_ORIGIN],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)
    return app


# uvicorn does not configure application loggers; without this, INFO is dropped.
logging.basicConfig(level=logging.INFO)

app = create_app()
