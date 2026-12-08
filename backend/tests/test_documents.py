"""GET /documents: original source documents. No OpenAI calls, no Chroma."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings

# The documents shipped with the project, with the titles the viewer shows.
REPOSITORY_DOCUMENTS = Settings.model_fields["documents_path"].default
KNOWN = {
    "cvs/daniel_mercer_cv": "Daniel Mercer",
    "job_descriptions/commercial_finance_business_partner_jd":
        "Commercial Finance Business Partner",
    "job_descriptions/creative_account_manager_jd": "Creative Account Manager",
    "job_descriptions/senior_management_accountant_jd": "Senior Management Accountant",
}


def _api(documents_path: Path) -> TestClient:
    app = main.create_app(lifespan=None)
    app.dependency_overrides[main.get_settings] = lambda: Settings(
        openai_api_key="test-key", documents_path=documents_path
    )
    return TestClient(app)


@pytest.mark.parametrize("document_id", KNOWN)
def test_returns_the_complete_original_document(document_id: str) -> None:
    response = _api(REPOSITORY_DOCUMENTS).get(
        "/documents", params={"document_id": document_id}
    )

    source = REPOSITORY_DOCUMENTS / f"{document_id}.md"
    assert response.status_code == 200
    assert response.json() == {
        "document_id": document_id,
        "title": KNOWN[document_id],
        "content": source.read_text(encoding="utf-8"),
    }


def test_title_falls_back_to_the_file_name(tmp_path: Path) -> None:
    (tmp_path / "cvs").mkdir()
    (tmp_path / "cvs" / "plain.md").write_text("No heading here.", encoding="utf-8")

    response = _api(tmp_path).get("/documents", params={"document_id": "cvs/plain"})

    assert response.json()["title"] == "plain"


@pytest.mark.parametrize(
    "document_id",
    [
        "cvs/nobody",
        "",
        "cvs",
        "cvs/alice.md",
        "secret",
        "../secret",
        "cvs/../../secret",
        "cvs/../secret",
        "cvs\\..\\..\\secret",
        "..%2Fsecret",
        "/etc/passwd",
        "{absolute}",
    ],
)
def test_unknown_and_path_like_ids_are_404(tmp_path: Path, document_id: str) -> None:
    documents = tmp_path / "documents"
    (documents / "cvs").mkdir(parents=True)
    (documents / "cvs" / "alice.md").write_text("# Alice", encoding="utf-8")
    # Real files that must stay unreachable: outside the folder, and outside
    # its two recognised subdirectories.
    (tmp_path / "secret.md").write_text("TOP SECRET", encoding="utf-8")
    (documents / "secret.md").write_text("TOP SECRET", encoding="utf-8")
    document_id = document_id.replace("{absolute}", str(tmp_path / "secret"))

    response = _api(documents).get("/documents", params={"document_id": document_id})

    assert response.status_code == 404
    assert "TOP SECRET" not in response.text


def test_browser_may_read_from_the_frontend_origin_only() -> None:
    api = _api(REPOSITORY_DOCUMENTS)
    params = {"document_id": "cvs/daniel_mercer_cv"}

    allowed = api.get(
        "/documents", params=params, headers={"Origin": "http://localhost:3000"}
    )
    other = api.get(
        "/documents", params=params, headers={"Origin": "http://example.com"}
    )

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in other.headers
