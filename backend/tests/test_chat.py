from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.chat import Draft, DraftPart, GenerationError
from app.ingestion import IngestionError, IngestionStore
from app.ingestion_api import ingestion_error_handler, router

SOURCE_A = {"chunk_id": "a", "document_id": "doc-a", "filename": "old.pdf", "pages": [1]}
SOURCE_B = {"chunk_id": "b", "document_id": "doc-b", "filename": "new.pdf", "pages": [2]}
PASSAGE_A = {"source": SOURCE_A, "text": "Form A is required."}
PASSAGE_B = {"source": SOURCE_B, "text": "Form A is due June 1."}


class Generator:
    def __init__(self, drafts):
        self.drafts = iter(drafts)
        self.calls = []

    def generate(self, question, history, passages, *, allow_search):
        self.calls.append((question, history, passages, allow_search))
        draft = next(self.drafts)
        if isinstance(draft, Exception):
            raise draft
        return draft


def draft(parts=(), unanswered=(), search_query=None):
    return Draft(
        parts=[DraftPart(text=text, source_ids=ids) for text, ids in parts],
        unanswered=list(unanswered),
        search_query=search_query,
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    store = IngestionStore(
        extract=lambda _: [("x", [1])], index=lambda *args: None,
        delete_index=lambda _: None, staging_root=tmp_path,
    )
    searches = []

    def search(set_id, question):
        searches.append(question)
        passage = PASSAGE_A if len(searches) == 1 else PASSAGE_B
        return {"candidates": [passage["source"]], "chunks": [passage]}

    monkeypatch.setattr("app.ingestion.retrieve_chunks", search)
    app = FastAPI()
    app.state.ingestions = store
    app.include_router(router)
    app.add_exception_handler(IngestionError, ingestion_error_handler)
    with TestClient(app) as client:
        current = store.create([("one.pdf", BytesIO(b"pdf"))])
        store._futures[0].result()
        yield store, client, f"/api/ingestions/{current['set_id']}/chat", searches
    store.close()


def test_reuse_and_resolved_search_keep_prior_evidence(setup):
    store, client, url, searches = setup
    generator = Generator([
        draft([("Form A is required.", ["a"])]),
        draft([("Form A.", ["a"])]),
        draft(search_query="When is Form A due?"),
        draft([("Form A is required.", ["a"]), ("Due June 1.", ["b"])]),
    ])
    store.answer_generator = generator
    first = client.post(url, json={"question": "What form?"}).json()
    second = client.post(url, json={"question": "Shorter?"}).json()
    third = client.post(url, json={"question": "When is it due?"}).json()
    assert first == {"status": "complete", "parts": [{"text": "Form A is required.", "citations": [SOURCE_A]}], "unanswered": [], "evidence": "searched"}
    assert second["evidence"] == "reused"
    assert third["parts"] == [
        {"text": "Form A is required.", "citations": [SOURCE_A]},
        {"text": "Due June 1.", "citations": [SOURCE_B]},
    ]
    assert searches == ["What form?", "When is Form A due?"]
    assert generator.calls[-1][2] == [PASSAGE_B, PASSAGE_A]
    assert generator.calls[-1][3] is False
    assert len(generator.calls[-1][1]) == 4


def test_partial_and_insufficient_answers(setup):
    store, client, url, _ = setup
    store.answer_generator = Generator([
        draft([("Form A.", ["a"])], ["Deadline"]),
        draft(search_query="Form A deadline?"),
        draft(unanswered=["Deadline"]),
    ])
    partial = client.post(url, json={"question": "Form and deadline?"}).json()
    assert partial["status"] == "partial"
    assert partial["unanswered"] == ["Deadline"]
    insufficient = client.post(url, json={"question": "Deadline?"}).json()
    assert insufficient["status"] == "insufficient_evidence"
    assert insufficient["parts"] == []


def test_invalid_drafts_and_provider_failure_do_not_commit(setup):
    store, client, url, _ = setup
    generator = Generator([
        draft([("Uncited", [])]),
        draft([("Invented", ["unknown"])]),
        draft(),
        GenerationError("offline"),
        draft([("Valid", ["b"])]),
    ])
    store.answer_generator = generator
    for _ in range(4):
        assert client.post(url, json={"question": "Question?"}).status_code == 503
    assert client.post(url, json={"question": "Question?"}).status_code == 200
    assert all(not call[1] for call in generator.calls)


@pytest.mark.parametrize("cited", [True, False])
def test_chat_recovers_incomplete_followup_without_search_query(tmp_path, monkeypatch, cited):
    generator = Generator([
        draft([("Form A is required.", ["a"])]) if cited else draft(unanswered=["Form"]),
        Draft(parts=[DraftPart(text="Unverified claim", source_ids=["unknown"])],
              unanswered=["Deadline"], search_query=None, prior_source_ids=["unknown"]),
        draft([("Form A is due June 1.", ["b"])]),
    ])
    store = IngestionStore(
        extract=lambda _: [("x", [1])], index=lambda *args: None,
        delete_index=lambda _: None, staging_root=tmp_path, answer_generator=generator,
    )
    searches = []
    fresh = [PASSAGE_B] + [
        {"source": {"chunk_id": f"fresh-{i}", "document_id": "doc-b",
                    "filename": "new.pdf", "pages": [i + 3]}, "text": f"Other fact {i}."}
        for i in range(9)
    ]

    def search(_, question):
        searches.append(question)
        return {"chunks": [PASSAGE_A] if len(searches) == 1 else fresh}

    monkeypatch.setattr("app.ingestion.retrieve_chunks", search)
    try:
        current = store.create([("one.pdf", BytesIO(b"pdf"))])
        store._futures[0].result(timeout=5)
        set_id = current["set_id"]
        store.chat(set_id, "Which form is required?")
        answer = store.chat(set_id, "When is it due?")

        assert searches == ["Which form is required?", "When is it due?\nWhich form is required?"]
        assert answer == {
            "status": "complete",
            "parts": [{"text": "Form A is due June 1.", "citations": [SOURCE_B]}],
            "unanswered": [], "evidence": "searched",
        }
        assert len(generator.calls) == 3
        assert generator.calls[1][3] is True
        assert generator.calls[2][3] is False
        assert generator.calls[2][2] == [PASSAGE_B, PASSAGE_A, *fresh[1:9]]
        assert generator.calls[2][1] == store._history[:2]
        assert len(store._history) == 4
        assert store._history[-1]["content"] == answer
    finally:
        store.close()


def test_chat_failure_log_identifies_the_step_without_private_text(tmp_path, monkeypatch, caplog):
    store = IngestionStore(
        extract=lambda _: [("x", [1])], index=lambda *args: None,
        delete_index=lambda _: None, staging_root=tmp_path,
        answer_generator=Generator([
            draft([("Valid", ["a"])]),
            draft([("Private model output", ["private source identifier"])]),
        ]),
    )

    def unavailable(*_):
        raise OSError("Private retrieval detail")

    try:
        current = store.create([("one.pdf", BytesIO(b"pdf"))])
        store._futures[0].result(timeout=5)
        set_id = current["set_id"]
        question = "Private question"
        monkeypatch.setattr("app.ingestion.retrieve_chunks", unavailable)
        with pytest.raises(IngestionError) as error:
            store.chat(set_id, question)
        assert (error.value.status, error.value.message) == (503, "Chat is unavailable.")
        assert f"set_id={set_id} turn=1" in caplog.text
        assert "passage retrieval: OSError" in caplog.text

        monkeypatch.setattr("app.ingestion.retrieve_chunks", lambda *_: {"chunks": [PASSAGE_A]})
        assert store.chat(set_id, "Initial question")["status"] == "complete"
        with pytest.raises(IngestionError) as error:
            store.chat(set_id, question)
        assert error.value.status == 503
        assert f"set_id={set_id} turn=2" in caplog.text
        assert "follow-up answer validation: Unknown citation." in caplog.text
        assert len(store._history) == 2
        for private in (question, "Private retrieval detail", "Private model output", "private source identifier"):
            assert private not in caplog.text
    finally:
        store.close()


def test_input_and_set_state(setup):
    store, client, url, _ = setup
    assert client.post("/api/ingestions/missing/chat", json={"question": "x"}).status_code == 404
    for body in ({}, {"question": " "}, {"question": 1}, {"question": "x", "extra": 1}):
        assert client.post(url, json=body).status_code == 422
    assert client.post(url, content="bad", headers={"content-type": "application/json"}).status_code == 422
    assert client.post(url, content='{"question":"x"}', headers={"content-type": "text/plain"}).status_code == 422
    with store._lock:
        store._active["documents"][0]["status"] = "failed"
    assert client.post(url, json={"question": "x"}).status_code == 409


def test_concurrent_chat_rejected_and_delete_waits(setup):
    store, client, url, _ = setup
    started, release, deleted = Event(), Event(), Event()

    class BlockingGenerator:
        def generate(self, question, history, passages, *, allow_search):
            started.set()
            assert release.wait(5)
            return draft([("Form A", ["a"])])

    store.answer_generator = BlockingGenerator()
    store._delete_index = lambda _: deleted.set()
    set_id = url.split("/")[3]
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            request = executor.submit(client.post, url, json={"question": "x"})
            assert started.wait(5)
            assert client.post(url, json={"question": "other"}).status_code == 409
            deletion = executor.submit(store.delete, set_id)
            assert not deleted.wait(0.1)
            release.set()
            assert request.result(timeout=5).status_code == 200
            deletion.result(timeout=5)
            assert deleted.is_set()
            assert client.post(url, json={"question": "x"}).status_code == 404
    finally:
        release.set()


@pytest.mark.parametrize(
    ("text", "old_text", "new_text"),
    [
        ("The newer policy requires June 1; the earlier policy required May 1.",
         "Policy effective 2023: deadline May 1.", "Policy effective 2024: deadline June 1."),
        ("The policies disagree between May 1 and June 1; their order is unclear.",
         "Deadline May 1. No effective date stated.", "Deadline June 1. No effective date stated."),
    ],
)
def test_conflicting_versions_preserve_both_citations(setup, monkeypatch, text, old_text, new_text):
    store, client, url, _ = setup
    passages = iter([
        {"source": SOURCE_A, "text": old_text},
        {"source": SOURCE_B, "text": new_text},
    ])

    def search(*_):
        passage = next(passages)
        return {"candidates": [passage["source"]], "chunks": [passage]}

    monkeypatch.setattr("app.ingestion.retrieve_chunks", search)
    store.answer_generator = Generator([
        draft([("Earlier deadline is May 1.", ["a"])]),
        draft(search_query="Compare policy deadlines"),
        draft([(text, ["a", "b"])]),
    ])
    assert client.post(url, json={"question": "Earlier deadline?"}).status_code == 200
    response = client.post(url, json={"question": "Compare the policies"})
    assert response.json()["parts"] == [{"text": text, "citations": [SOURCE_A, SOURCE_B]}]


@pytest.mark.parametrize("archived", [False, True])
def test_compound_search_preserves_requested_prior_and_new_passage(setup, monkeypatch, archived):
    store, client, url, _ = setup
    searches = []
    fresh = [
        {"source": {"chunk_id": f"fresh-{i}", "document_id": "doc-b",
                    "filename": "new.pdf", "pages": [i + 1]},
         "text": "Deadline June 1." if i == 0 else f"Other passage {i}."}
        for i in range(10)
    ]

    def search(_, question):
        searches.append(question)
        chunks = [PASSAGE_A] if len(searches) == 1 else fresh
        return {"candidates": [item["source"] for item in chunks], "chunks": chunks}

    monkeypatch.setattr("app.ingestion.retrieve_chunks", search)
    drafts = [draft([("Form A is required.", ["a"])])]
    if archived:
        drafts.extend([draft(search_query="Other facts"), draft([("Other", ["fresh-0"])])])
    drafts.append(Draft(parts=[], unanswered=[], search_query="Form A and its deadline",
                        prior_source_ids=["a"]))
    if archived:
        drafts.append(draft([("Form A is required.", ["a"])], ["Deadline"]))
    drafts.append(draft([("Form A is required.", ["a"]),
                         ("Deadline is June 1.", ["fresh-0"])]))
    generator = Generator(drafts)
    store.answer_generator = generator
    assert client.post(url, json={"question": "What form?"}).status_code == 200
    if archived:
        assert client.post(url, json={"question": "Other facts"}).status_code == 200
    response = client.post(url, json={"question": "Which form and when is it due?"})
    assert response.status_code == 200
    assert response.json()["parts"] == [
        {"text": "Form A is required.", "citations": [SOURCE_A]},
        {"text": "Deadline is June 1.", "citations": [fresh[0]["source"]]},
    ]
    assert response.json()["evidence"] == "searched"
    assert generator.calls[-1][2][0] == fresh[0]
    assert PASSAGE_A in generator.calls[-1][2]
    assert len(generator.calls[-1][2]) <= 10
    assert searches[-1] == "Form A and its deadline"


def test_failed_followup_does_not_change_context(setup):
    store, client, url, _ = setup
    generator = Generator([
        draft([("Form A", ["a"])]),
        draft(search_query="Form A deadline"),
        draft([("Bad source", ["unknown"])]),
        draft([("Form A", ["a"])]),
    ])
    store.answer_generator = generator
    assert client.post(url, json={"question": "What form?"}).status_code == 200
    assert client.post(url, json={"question": "When due?"}).status_code == 503
    assert client.post(url, json={"question": "Repeat?"}).status_code == 200
    assert len(generator.calls[-1][1]) == 2
    assert generator.calls[-1][2] == [PASSAGE_A]


def test_empty_search_returns_insufficient_without_generation(setup, monkeypatch):
    store, client, url, _ = setup
    generator = Generator([])
    store.answer_generator = generator
    monkeypatch.setattr(
        "app.ingestion.retrieve_chunks", lambda *_: {"candidates": [], "chunks": []}
    )
    response = client.post(url, json={"question": "Missing fact?"})
    assert response.json() == {
        "status": "insufficient_evidence", "parts": [],
        "unanswered": ["Missing fact?"], "evidence": "searched",
    }
    assert generator.calls == []


def test_search_failure_does_not_commit_followup(setup, monkeypatch):
    store, client, url, _ = setup
    generator = Generator([
        draft([("Form A", ["a"])]),
        draft(search_query="Form A deadline"),
        draft([("Form A", ["a"])]),
    ])
    store.answer_generator = generator
    assert client.post(url, json={"question": "What form?"}).status_code == 200

    def fail(*_):
        raise RuntimeError("Search unavailable")

    monkeypatch.setattr("app.ingestion.retrieve_chunks", fail)
    assert client.post(url, json={"question": "When due?"}).status_code == 503
    assert client.post(url, json={"question": "Repeat?"}).status_code == 200
    assert len(generator.calls[-1][1]) == 2
    assert generator.calls[-1][2] == [PASSAGE_A]


def test_old_cited_page_can_be_reused_after_ten_new_passages(setup, monkeypatch):
    store, client, url, _ = setup
    searches = []
    fresh = [
        {"source": {"chunk_id": f"new-{i}", "document_id": "doc-b",
                    "filename": "new.pdf", "pages": [i + 1]}, "text": f"New fact {i}."}
        for i in range(10)
    ]

    def search(_, question):
        searches.append(question)
        chunks = [PASSAGE_A] if len(searches) == 1 else fresh
        return {"candidates": [item["source"] for item in chunks], "chunks": chunks}

    monkeypatch.setattr("app.ingestion.retrieve_chunks", search)
    generator = Generator([
        draft([("Form A is required.", ["a"])]),
        draft(search_query="Find new facts"),
        draft([("New fact", ["new-0"])]),
        Draft(parts=[], unanswered=[], search_query="What form was required?",
              prior_source_ids=["a"]),
        draft([("Form A is required.", ["a"])]),
    ])
    store.answer_generator = generator
    assert client.post(url, json={"question": "What form?"}).status_code == 200
    assert client.post(url, json={"question": "Find new facts"}).status_code == 200
    response = client.post(url, json={"question": "Repeat the form?"})
    assert response.status_code == 200
    assert response.json()["parts"] == [
        {"text": "Form A is required.", "citations": [SOURCE_A]}
    ]
    assert response.json()["evidence"] == "reused"
    assert searches == ["What form?", "Find new facts"]
    assert PASSAGE_A in generator.calls[-1][2]
    assert len(generator.calls[-1][2]) <= 10
    assert generator.calls[-1][3] is False
