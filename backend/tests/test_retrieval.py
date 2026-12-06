import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import retrieval
from app.ingestion import IngestionError, IngestionStore
from app.ingestion_api import ingestion_error_handler, router


def test_hybrid_reranks_two_documents_and_keeps_sources(monkeypatch):
    set_id = uuid4().hex
    calls = []

    def chunk(text, document_id, filename, pages):
        return SimpleNamespace(
            uuid=uuid4(),
            properties={
                "text": text,
                "document_id": document_id,
                "filename": filename,
                "pages": pages,
            },
        )

    objects = [chunk("first", "a", "one.pdf", [1])]
    objects.extend(chunk(f"filler {i}", "a", "one.pdf", [1]) for i in range(10))
    objects.append(chunk("second", "b", "two.pdf", [2, 3]))

    class Client:
        collections = None

        def __init__(self):
            self.collections = self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, name):
            self.name = name
            return SimpleNamespace(query=self)

        def hybrid(self, **kwargs):
            calls.append((self.name, kwargs))
            return SimpleNamespace(objects=objects)

    monkeypatch.setattr(retrieval.weaviate, "connect_to_local", lambda: Client())
    monkeypatch.setattr(
        retrieval, "_scores", lambda question, texts: [0.8] + [0.1] * 10 + [0.9]
    )
    result = retrieval.retrieve(set_id, "question")
    assert calls[0][0] == "Intellidoc" + set_id
    assert calls[0][1]["query"] == "question"
    assert calls[0][1]["alpha"] == 0.5
    assert calls[0][1]["target_vector"] == "content"
    assert calls[0][1]["query_properties"] == ["text"]
    assert calls[0][1]["limit"] == 40
    assert len(result["candidates"]) == 12
    assert [source["chunk_id"] for source in result["candidates"]] == [
        str(item.uuid) for item in objects
    ]
    assert len(result["chunks"]) == 10
    assert [item["source"]["filename"] for item in result["chunks"][:2]] == [
        "two.pdf",
        "one.pdf",
    ]
    assert [item["source"]["pages"] for item in result["chunks"][:2]] == [[2, 3], [1]]
    assert [item["text"] for item in result["chunks"][:2]] == ["second", "first"]
    assert [item["source"]["chunk_id"] for item in result["chunks"][:2]] == [
        str(objects[-1].uuid),
        str(objects[0].uuid),
    ]


def test_endpoint_validates_request_and_set_state(tmp_path, monkeypatch):
    store = IngestionStore(
        extract=lambda _: [("x", [1])],
        index=lambda *args: None,
        delete_index=lambda _: None,
        staging_root=tmp_path,
    )
    app = FastAPI()
    app.state.ingestions = store
    app.include_router(router)
    app.add_exception_handler(IngestionError, ingestion_error_handler)
    monkeypatch.setattr(
        "app.ingestion.retrieve_chunks",
        lambda set_id, question: {"candidates": [], "chunks": []},
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/ingestions/missing/retrieve", json={"question": "x"}
            ).status_code
            == 404
        )
        current = store.create([("one.pdf", BytesIO(b"pdf"))])
        store._futures[0].result()
        url = f"/api/ingestions/{current['set_id']}/retrieve"
        assert (
            client.post(
                url, content='{"question":"x"}', headers={"content-type": "text/plain"}
            ).status_code
            == 422
        )
        assert (
            "requestBody"
            in client.get("/openapi.json").json()["paths"][
                "/api/ingestions/{set_id}/retrieve"
            ]["post"]
        )
        for invalid in (
            {},
            {"question": " "},
            {"question": 4},
            {"question": "x", "extra": 1},
        ):
            response = client.post(url, json=invalid)
            assert response.status_code == 422
            assert response.json()["code"] == "invalid_request"
        for body in ('{"question":' + "1" * 5000 + "}", "[" * 2000 + "]" * 2000):
            response = client.post(
                url, content=body, headers={"content-type": "application/json"}
            )
            assert response.status_code == 422
            assert response.json()["code"] == "invalid_request"
        assert client.post(url, json={"question": "where?"}).json() == {
            "candidates": [],
            "chunks": [],
        }

        def fail(*args):
            raise RuntimeError("service down")

        monkeypatch.setattr("app.ingestion.retrieve_chunks", fail)
        response = client.post(url, json={"question": "where?"})
        assert response.status_code == 503
        assert response.json()["code"] == "unavailable"
        with store._lock:
            store._active["documents"][0]["status"] = "failed"
        assert client.post(url, json={"question": "x"}).status_code == 409
    store.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_scores_batches_without_loading_a_model(monkeypatch, device):
    batches = []
    devices = []

    class Batch(dict):
        def to(self, target):
            devices.append(target)
            return self

    def tokenize(questions, texts, **kwargs):
        batches.append((questions, texts, kwargs))
        return Batch(texts=texts)

    class Logits:
        def __init__(self, texts):
            self.texts = texts

        def reshape(self, size):
            assert size == -1
            return self

        def tolist(self):
            return [float(text) for text in self.texts]

    def model(texts):
        return SimpleNamespace(logits=Logits(texts))

    model.device = device
    monkeypatch.setattr(retrieval, "_model", lambda: (tokenize, model))
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext)
    )
    assert retrieval._scores("q", [str(i) for i in range(17)]) == list(
        map(float, range(17))
    )
    assert [len(batch[1]) for batch in batches] == [8, 8, 1]
    assert devices == [device, device, device]
    assert all(batch[0] == ["q"] * len(batch[1]) for batch in batches)
    assert all(
        batch[2]["max_length"] == 512 and batch[2]["truncation"] for batch in batches
    )


@pytest.mark.parametrize(("cuda_available", "device"), [(True, "cuda"), (False, "cpu")])
def test_reranker_device_follows_cuda_availability(monkeypatch, cuda_available, device):
    loaded = []

    class Model:
        def to(self, target):
            loaded.append(target)
            return self

        def eval(self):
            pass

    transformer = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: object()),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=lambda _: Model()),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformer)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda_available))
    )
    retrieval._model.cache_clear()
    try:
        retrieval._model()
        assert loaded == [device]
    finally:
        retrieval._model.cache_clear()


@pytest.mark.parametrize(
    ("configured", "available", "expected"),
    [("cpu", True, "cpu"), ("cuda", True, "cuda"), ("auto", False, "cpu")],
)
def test_reranker_device_obeys_configuration(monkeypatch, configured, available, expected):
    loaded = []

    class Model:
        def to(self, target):
            loaded.append(target)
            return self

        def eval(self):
            pass

    monkeypatch.setattr(retrieval, "get_config", lambda: SimpleNamespace(reranker_device=configured))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: object()),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=lambda _: Model()),
    ))
    retrieval._model.cache_clear()
    try:
        retrieval._model()
        assert loaded == [expected]
    finally:
        retrieval._model.cache_clear()


def test_explicit_cuda_unavailable_reports_configuration_error(monkeypatch):
    monkeypatch.setattr(retrieval, "get_config", lambda: SimpleNamespace(reranker_device="cuda"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: object()),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=lambda _: object()),
    ))
    retrieval._model.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="CUDA.*unavailable"):
            retrieval._model()
    finally:
        retrieval._model.cache_clear()


def test_empty_search_does_not_score(monkeypatch):
    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, name):
            return SimpleNamespace(query=self)

        def hybrid(self, **kwargs):
            return SimpleNamespace(objects=[])

        @property
        def collections(self):
            return self

    def fail(*args):
        raise AssertionError("Empty search should not score")

    monkeypatch.setattr(retrieval.weaviate, "connect_to_local", Client)
    monkeypatch.setattr(retrieval, "_scores", fail)
    assert retrieval.retrieve(uuid4().hex, "q") == {"candidates": [], "chunks": []}


def test_delete_waits_for_inflight_retrieval(tmp_path, monkeypatch):
    started, release, deleted = Event(), Event(), Event()
    store = IngestionStore(
        extract=lambda _: [("x", [1])],
        index=lambda *args: None,
        delete_index=lambda _: deleted.set(),
        staging_root=tmp_path,
    )
    current = store.create([("one.pdf", BytesIO(b"pdf"))])
    store._futures[0].result()

    def search(*args):
        started.set()
        assert release.wait(5)
        return {"candidates": [], "chunks": []}

    monkeypatch.setattr("app.ingestion.retrieve_chunks", search)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            search_future = executor.submit(
                store.retrieve, current["set_id"], "question"
            )
            assert started.wait(5)
            delete_future = executor.submit(store.delete, current["set_id"])
            assert not deleted.wait(0.1)
            release.set()
            assert search_future.result(timeout=5) == {"candidates": [], "chunks": []}
            delete_future.result(timeout=5)
            assert deleted.is_set()
    finally:
        release.set()
        store.close()
