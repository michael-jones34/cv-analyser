"""Tests for the conversation module. The OpenAI client is always a mock."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.conversation import (
    INSTRUCTIONS,
    DocumentNotFoundError,
    Message,
    ReplyError,
    build_input,
    get_reply,
    load_document,
)


@pytest.fixture
def documents_path(tmp_path: Path) -> Path:
    root = tmp_path / "documents"
    (root / "cvs").mkdir(parents=True)
    (root / "job_descriptions").mkdir()
    (root / "cvs" / "alice.md").write_text("# Alice", encoding="utf-8")
    (root / "job_descriptions" / "analyst.md").write_text("# Analyst", encoding="utf-8")
    # A readable Markdown file just outside the document directories.
    (tmp_path / "secret.md").write_text("secret", encoding="utf-8")
    return root


def _client(status: str = "completed", text: str = "A reply.") -> MagicMock:
    client = MagicMock()
    client.responses.create.return_value = MagicMock(status=status, output_text=text)
    return client


def test_load_document_returns_full_text(documents_path: Path) -> None:
    assert load_document(documents_path, "cvs/alice", "cv") == "# Alice"


@pytest.mark.parametrize(
    "document_id",
    ["cvs/nobody", "../secret", "cvs/../../secret", "cvs/alice.md", ""],
)
def test_load_document_rejects_unknown_ids(documents_path: Path, document_id: str) -> None:
    with pytest.raises(DocumentNotFoundError):
        load_document(documents_path, document_id, "cv")


def test_load_document_rejects_absolute_path(documents_path: Path) -> None:
    absolute = str(documents_path.parent / "secret")

    with pytest.raises(DocumentNotFoundError):
        load_document(documents_path, absolute, "cv")


def test_load_document_rejects_wrong_type(documents_path: Path) -> None:
    with pytest.raises(DocumentNotFoundError):
        load_document(documents_path, "job_descriptions/analyst", "cv")


def test_build_input_orders_instructions_documents_then_history() -> None:
    items = build_input("CV BODY", "JD BODY", [Message(role="user", content="Hello")])

    # Equality also shows that no document text reaches the developer message.
    assert items[0] == {"role": "developer", "content": INSTRUCTIONS}
    assert items[1]["role"] == "user"
    assert "<cv>\nCV BODY\n</cv>" in items[1]["content"]
    assert "<job_description>\nJD BODY\n</job_description>" in items[1]["content"]
    assert items[2] == {"role": "user", "content": "Hello"}


def test_build_input_keeps_order_and_marks_only_assistant_turns() -> None:
    messages = [
        Message(role="user", content="first"),
        Message(role="assistant", content="second"),
        Message(role="user", content="third"),
    ]

    history = build_input("cv", "jd", messages)[2:]

    assert history == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second", "phase": "final_answer"},
        {"role": "user", "content": "third"},
    ]


def test_get_reply_sends_request_and_returns_text() -> None:
    client = _client(text="You are a good fit.")
    items = build_input("CV BODY", "JD BODY", [Message(role="user", content="Fit?")])

    reply = get_reply(client, "model-under-test", items)

    assert reply == "You are a good fit."
    client.responses.create.assert_called_once_with(
        model="model-under-test",
        input=items,
        store=False,
    )


@pytest.mark.parametrize(
    ("status", "text"),
    [("completed", ""), ("incomplete", "Half a rep"), ("failed", "")],
)
def test_get_reply_raises_on_unusable_response(status: str, text: str) -> None:
    with pytest.raises(ReplyError):
        get_reply(_client(status, text), "model-under-test", [])
