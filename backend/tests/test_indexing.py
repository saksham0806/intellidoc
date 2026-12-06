from types import SimpleNamespace
from uuid import uuid4

import pytest

from app import indexing


class FakeCollection:
    def __init__(self) -> None:
        self.objects = {}
        self.data = self
        self.fail_delete = False

    def delete_many(self, where):
        if self.fail_delete:
            return SimpleNamespace(matches=1, successful=0, failed=1)
        matching = [key for key, value in self.objects.items() if value["document_id"] == where]
        for key in matching:
            del self.objects[key]
        return SimpleNamespace(matches=len(matching), successful=len(matching), failed=0)

    def insert(self, uuid, properties):
        self.objects[uuid] = properties


class FakeClient:
    def __init__(self) -> None:
        self.collections = self
        self.items = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def exists(self, name):
        return name in self.items

    def create(self, name, **kwargs):
        self.items[name] = FakeCollection()

    def get(self, name):
        return self.items[name]

    def delete(self, name):
        del self.items[name]


@pytest.fixture
def client(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(indexing.weaviate, "connect_to_local", lambda: client)
    monkeypatch.setattr(
        indexing.Filter,
        "by_property",
        lambda name: SimpleNamespace(equal=lambda value: value),
    )
    return client


def test_replacement_clears_only_its_old_chunks_and_preserves_page_sources(client):
    set_id, first_id, second_id = (str(uuid4()) for _ in range(3))
    indexing.index_document(set_id, first_id, "one.pdf", [("old", [1]), ("old two", [2])])
    indexing.index_document(set_id, second_id, "two.pdf", [("other", [3])])
    collection = client.get(indexing._collection_name(set_id))
    original_ids = set(collection.objects)

    indexing.index_document(set_id, first_id, "replacement.pdf", [("new", [4, 5])])

    assert len(collection.objects) == 2
    assert len(set(collection.objects) & original_ids) == 2
    assert {item["text"] for item in collection.objects.values()} == {"new", "other"}
    replacement = next(item for item in collection.objects.values() if item["text"] == "new")
    assert replacement == {
        "text": "new", "set_id": set_id, "document_id": first_id,
        "filename": "replacement.pdf", "pages": [4, 5],
    }
    indexing.delete_set_index(set_id)
    assert not client.items


def test_cleanup_failure_prevents_new_chunks(client):
    set_id, document_id = str(uuid4()), str(uuid4())
    indexing.index_document(set_id, document_id, "one.pdf", [("old", [1])])
    collection = client.get(indexing._collection_name(set_id))
    collection.fail_delete = True

    with pytest.raises(RuntimeError, match="clear previous"):
        indexing.index_document(set_id, document_id, "new.pdf", [("new", [2])])

    assert [item["text"] for item in collection.objects.values()] == ["old"]


def test_retry_removes_chunks_written_before_processing_failed(client):
    set_id, document_id = str(uuid4()), str(uuid4())

    def interrupted_chunks():
        yield "partial", [1]
        raise RuntimeError("processing failed")

    with pytest.raises(RuntimeError, match="processing failed"):
        indexing.index_document(set_id, document_id, "one.pdf", interrupted_chunks())

    indexing.index_document(set_id, document_id, "new.pdf", [("complete", [2])])
    collection = client.get(indexing._collection_name(set_id))
    assert [item["text"] for item in collection.objects.values()] == ["complete"]


def test_stale_cleanup_only_removes_owned_collections(client):
    stale = "Intellidoc" + uuid4().hex
    client.items.update({stale: FakeCollection(), "IntellidocOther": FakeCollection()})
    client.list_all = lambda simple: dict.fromkeys(client.items)

    indexing.delete_stale_indexes()

    assert list(client.items) == ["IntellidocOther"]
