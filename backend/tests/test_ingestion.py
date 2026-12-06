from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event

import pytest

from app.extraction import DocumentError
from app.ingestion import IngestionError, IngestionStore


def upload(name: str, content: bytes) -> tuple[str, BytesIO]:
    return name, BytesIO(content)


def finish(store: IngestionStore) -> None:
    for future in store._futures:
        future.result(timeout=5)


def test_scan_replacement_preserves_other_documents(tmp_path) -> None:
    indexed = []
    deleted = []

    def extract(path):
        if path.read_bytes() == b"scan":
            raise DocumentError("ocr_required", "Upload a searchable PDF.")
        return [(path.read_text(), [1, 2])]

    def index(set_id, document_id, filename, chunks):
        indexed.append((set_id, document_id, filename, list(chunks)))

    store = IngestionStore(extract, index, deleted.append, tmp_path)
    try:
        created = store.create([upload("a.pdf", b"a"), upload("b.pdf", b"b"), upload("scan.pdf", b"scan")])
        assert created["status"] == "processing"
        finish(store)
        failed = store.status(created["set_id"])
        assert failed["status"] == "failed"
        assert [doc["status"] for doc in failed["documents"]] == ["ready", "ready", "failed"]
        failed_id = failed["documents"][2]["document_id"]
        replaced = store.replace(created["set_id"], failed_id, upload("replacement.pdf", b"c"))
        assert replaced["documents"][2]["document_id"] == failed_id
        assert replaced["documents"][2]["status"] == "processing"
        finish(store)
        assert store.status(created["set_id"])["status"] == "ready"
        assert [entry[2] for entry in indexed] == ["a.pdf", "b.pdf", "replacement.pdf"]
        assert all(entry[3][0][1] == [1, 2] for entry in indexed)
        with pytest.raises(IngestionError) as error:
            store.replace(created["set_id"], failed_id, upload("x.pdf", b"x"))
        assert error.value.status == 409
        store.delete(created["set_id"])
        assert deleted == [created["set_id"]]
        assert not (tmp_path / created["set_id"]).exists()
        with pytest.raises(IngestionError) as error:
            store.status(created["set_id"])
        assert error.value.status == 404
    finally:
        store.close()


def test_delete_waits_for_processing_and_preserves_state_on_cleanup_failure(tmp_path) -> None:
    started = Event()
    release = Event()
    cleanup_started = Event()
    attempts = []
    indexed = []

    def index(set_id, document_id, filename, chunks):
        started.set()
        assert release.wait(5)
        indexed.append(filename)

    def delete_index(set_id):
        attempts.append(set_id)
        assert not (tmp_path / set_id).exists()
        cleanup_started.set()
        if len(attempts) == 1:
            raise OSError("unavailable")

    store = IngestionStore(lambda path: [("text", [1])], index, delete_index, tmp_path)
    try:
        created = store.create([upload("a.pdf", b"a"), upload("b.pdf", b"b")])
        assert started.wait(5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            deletion = executor.submit(store.delete, created["set_id"])
            assert not cleanup_started.wait(0.05)
            release.set()
            with pytest.raises(IngestionError) as error:
                deletion.result(timeout=5)
        assert error.value.status == 503
        assert indexed == ["a.pdf", "b.pdf"]
        pending = store.status(created["set_id"])
        assert pending["status"] == "failed"
        assert all(doc["error"]["code"] == "deletion_pending" for doc in pending["documents"])
        with pytest.raises(IngestionError) as error:
            store.replace(
                created["set_id"], pending["documents"][0]["document_id"], upload("c.pdf", b"c")
            )
        assert error.value.status == 409
        with pytest.raises(IngestionError) as error:
            store.create([upload("other.pdf", b"b")])
        assert error.value.status == 409
        store.delete(created["set_id"])
        assert attempts == [created["set_id"], created["set_id"]]
    finally:
        release.set()
        store.close()


def test_rejected_batch_does_not_create_a_set(tmp_path) -> None:
    class BrokenStream(BytesIO):
        def read(self, *args):
            raise OSError("read failed")

    store = IngestionStore(lambda path: [], lambda *args: None, lambda set_id: None, tmp_path)
    try:
        with pytest.raises(IngestionError) as error:
            store.create([upload("a.pdf", b"a"), ("b.pdf", BrokenStream())])
        assert error.value.status == 503
        assert list(tmp_path.iterdir()) == []
        created = store.create([upload("good.pdf", b"a")])
        finish(store)
        store.delete(created["set_id"])
    finally:
        store.close()


def test_lazy_scan_failure_does_not_require_index_cleanup(tmp_path) -> None:
    calls = []

    def extract(path):
        raise DocumentError("ocr_required", "Upload a searchable PDF.")
        yield

    store = IngestionStore(extract, lambda *args: calls.append("index"), calls.append, tmp_path)
    try:
        created = store.create([upload("scan.pdf", b"scan")])
        finish(store)
        assert store.status(created["set_id"])["status"] == "failed"
        store.delete(created["set_id"])
        assert calls == []
    finally:
        store.close()


def test_close_clears_active_set(tmp_path) -> None:
    deleted = []
    store = IngestionStore(
        lambda path: [("text", [1])], lambda *args: None, deleted.append, tmp_path
    )
    created = store.create([upload("a.pdf", b"a")])
    finish(store)
    store.close()
    assert deleted == [created["set_id"]]
    assert not (tmp_path / created["set_id"]).exists()
    with pytest.raises(IngestionError) as error:
        store.status(created["set_id"])
    assert error.value.status == 404
