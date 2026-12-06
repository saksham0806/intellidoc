from functools import partial
from time import monotonic, sleep
from types import SimpleNamespace

from fastapi.testclient import TestClient
from test_indexing import FakeClient, FakeCollection

from app import indexing, retrieval
from app.chat import Draft, DraftPart
from app.extraction import DocumentError
from app.ingestion import IngestionStore
from app.main import app


def test_active_set_through_the_api(tmp_path, monkeypatch):
    indexed = {}

    def extract(path):
        text = path.read_text()
        if text == "scan":
            raise DocumentError("ocr_required", "Replace with a searchable PDF.")
        return [(text, [1])]

    def index(set_id, document_id, filename, chunks):
        indexed.setdefault(set_id, {})[document_id] = (filename, list(chunks))

    def poll(client, url, wanted):
        deadline = monotonic() + 5
        while monotonic() < deadline:
            result = client.get(url)
            assert result.status_code == 200
            state = result.json()
            if state["status"] == wanted:
                return state
            sleep(0.01)
        raise AssertionError(f"Expected {wanted}, last status was {state}")

    monkeypatch.setattr(
        "app.main.IngestionStore", partial(IngestionStore, extract, index, indexed.pop, tmp_path)
    )
    monkeypatch.setattr("app.main.delete_stale_indexes", lambda: None)
    with TestClient(app) as client:
        accepted = client.post("/api/ingestions", files=[
            ("files", (f"{name}.pdf", name.encode(), "application/pdf"))
            for name in ("first", "second", "scan")
        ])
        assert accepted.status_code == 202
        url = accepted.headers["location"]
        failed = poll(client, url, "failed")
        first, second, scan = failed["documents"]
        assert first["status"] == second["status"] == "ready"
        assert scan["error"]["code"] == "ocr_required"

        replacement = client.put(
            f"{url}/documents/{scan['document_id']}",
            files={"file": ("searchable.pdf", b"third", "application/pdf")},
        )
        assert replacement.status_code == 202
        ready = poll(client, url, "ready")
        assert ready["documents"][:2] == [first, second]
        assert ready["documents"][2]["document_id"] == scan["document_id"]
        assert indexed[ready["set_id"]][scan["document_id"]] == (
            "searchable.pdf", [("third", [1])]
        )

        assert client.delete(url).status_code == 204
        assert client.get(url).status_code == 404
        assert not indexed


def test_ingestion_retrieval_and_conversation_share_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    database = FakeClient()
    searches = []
    calls = []

    def hybrid(collection, **kwargs):
        searches.append(kwargs["query"])
        return SimpleNamespace(objects=[
            SimpleNamespace(uuid=key, properties=value)
            for key, value in collection.objects.items()
            if kwargs["query"] != "form" or value["text"] == "form"
            if kwargs["query"] != "old-only" or value["text"] == "form"
        ])

    class Generator:
        def generate(self, question, history, passages, *, allow_search):
            calls.append((question, history, passages, allow_search))
            if allow_search and question in {"deadline", "old-only"}:
                query = "form deadline" if question == "deadline" else question
                return Draft(parts=[], unanswered=[], search_query=query)
            if question == "old-only" and not any(p["text"] == "form" for p in passages):
                return Draft(parts=[], unanswered=[question], search_query=None)
            return Draft(
                parts=[DraftPart(text=p["text"], source_ids=[p["source"]["chunk_id"]])
                       for p in passages],
                unanswered=[], search_query=None,
            )

    def extract(path):
        text = path.read_text()
        if text == "scan":
            raise DocumentError("ocr_required", "Replace with a searchable PDF.")
        return [(text, [1 if text == "form" else 2])]

    monkeypatch.setattr(indexing.weaviate, "connect_to_local", lambda: database)
    database.list_all = lambda simple: dict.fromkeys(database.items)
    monkeypatch.setattr(indexing.Filter, "by_property", lambda _: SimpleNamespace(equal=lambda v: v))
    monkeypatch.setattr(FakeCollection, "query", property(lambda self: self), raising=False)
    monkeypatch.setattr(FakeCollection, "hybrid", hybrid, raising=False)
    monkeypatch.setattr(retrieval, "_scores", lambda question, texts: [1.0] * len(texts))
    monkeypatch.setattr("app.main.OpenAIAnswers", Generator)
    monkeypatch.setattr("app.main.IngestionStore", partial(IngestionStore, extract=extract, staging_root=tmp_path))

    with TestClient(app) as client:
        accepted = client.post("/api/ingestions", files=[
            ("files", ("form.pdf", b"form", "application/pdf")),
            ("files", ("scan.pdf", b"scan", "application/pdf")),
        ])
        assert accepted.status_code == 202
        url = accepted.headers["location"]
        client.app.state.ingestions._futures[0].result(timeout=5)
        failed = client.get(url).json()
        assert failed["status"] == "failed"
        assert client.post(url + "/chat", json={"question": "form"}).status_code == 409
        document = failed["documents"][1]["document_id"]
        assert client.put(url + "/documents/" + document, files={
            "file": ("deadline.pdf", b"deadline", "application/pdf")
        }).status_code == 202
        client.app.state.ingestions._futures[-1].result(timeout=5)
        assert client.get(url).json()["status"] == "ready"
        response = client.post(url + "/retrieve", json={"question": "both"})
        assert response.status_code == 200
        result = response.json()
        assert {(p["source"]["filename"], tuple(p["source"]["pages"])) for p in result["chunks"]} == {
            ("form.pdf", (1,)), ("deadline.pdf", (2,))
        }
        answer = client.post(url + "/chat", json={"question": "form"}).json()
        assert answer["evidence"] == "searched"
        assert answer["parts"][0]["citations"][0]["filename"] == "form.pdf"
        assert calls[0][1] == []
        reused = client.post(url + "/chat", json={"question": "shorter"}).json()
        assert reused["evidence"] == "reused"
        assert reused["parts"][0]["citations"][0]["pages"] == [1]
        answer = client.post(url + "/chat", json={"question": "deadline"}).json()
        assert answer["evidence"] == "searched"
        assert {p["citations"][0]["filename"] for p in answer["parts"]} == {"form.pdf", "deadline.pdf"}
        assert {(p["citations"][0]["filename"], tuple(p["citations"][0]["pages"]))
                for p in answer["parts"]} == {("form.pdf", (1,)), ("deadline.pdf", (2,))}
        assert searches == ["both", "form", "form deadline"]
        assert len(calls[-1][1]) == 4
        assert client.delete(url).status_code == 204
        assert not database.items
        assert client.post(url + "/chat", json={"question": "both"}).status_code == 404
        accepted = client.post("/api/ingestions", files={
            "files": ("new.pdf", b"new", "application/pdf")
        })
        assert accepted.status_code == 202
        new_url = accepted.headers["location"]
        client.app.state.ingestions._futures[0].result(timeout=5)
        answer = client.post(new_url + "/chat", json={"question": "new"}).json()
        assert answer["status"] == "complete"
        assert calls[-1][1] == []
        answer = client.post(new_url + "/chat", json={"question": "old-only"}).json()
        assert answer["status"] == "insufficient_evidence"


def test_restart_cleans_stale_storage_before_accepting_set(tmp_path, monkeypatch):
    from uuid import uuid4

    database = FakeClient()
    stale_id = uuid4().hex
    stale = tmp_path / stale_id
    stale.mkdir()
    (stale / "upload.pdf").write_text("old")
    unrelated = tmp_path / "notes"
    unrelated.mkdir()
    database.items["Intellidoc" + stale_id] = FakeCollection()
    database.items["Other"] = FakeCollection()
    database.list_all = lambda simple: dict.fromkeys(database.items)
    monkeypatch.setattr(indexing.weaviate, "connect_to_local", lambda: database)
    monkeypatch.setattr(indexing.Filter, "by_property", lambda _: SimpleNamespace(equal=lambda v: v))
    monkeypatch.setattr("app.main.IngestionStore", partial(
        IngestionStore, extract=lambda path: [("new", [1])], staging_root=tmp_path
    ))
    with TestClient(app) as client:
        assert client.get(f"/api/ingestions/{stale_id}").status_code == 404
        accepted = client.post("/api/ingestions", files={
            "files": ("new.pdf", b"new", "application/pdf")
        })
        assert accepted.status_code == 202
        client.app.state.ingestions._futures[0].result(timeout=5)
        assert not stale.exists()
        assert unrelated.exists()
        assert "Intellidoc" + stale_id not in database.items
        assert "Other" in database.items


def test_failed_restart_cleanup_can_be_retried(tmp_path, monkeypatch):
    attempts = []

    def cleanup():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("database unavailable")

    monkeypatch.setattr("app.main.delete_stale_indexes", cleanup)
    monkeypatch.setattr("app.main.IngestionStore", partial(
        IngestionStore, extract=lambda path: [("new", [1])],
        index=lambda *args: None, delete_index=lambda _: None, staging_root=tmp_path,
    ))
    with TestClient(app) as client:
        files = {"files": ("new.pdf", b"new", "application/pdf")}
        assert client.post("/api/ingestions", files=files).status_code == 503
        assert client.post("/api/ingestions", files=files).status_code == 202
        assert len(attempts) == 2
