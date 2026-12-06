import re
from collections.abc import Iterable
from uuid import UUID, uuid5

import weaviate
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.classes.query import Filter


def _collection_name(set_id: str) -> str:
    return f"Intellidoc{UUID(set_id).hex}"


def index_document(
    set_id: str,
    document_id: str,
    filename: str,
    chunks: Iterable[tuple[str, list[int]]],
) -> None:
    name = _collection_name(set_id)
    document_uuid = UUID(document_id)
    with weaviate.connect_to_local() as client:
        if not client.collections.exists(name):
            client.collections.create(
                name=name,
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="set_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
                    Property(name="document_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
                    Property(name="filename", data_type=DataType.TEXT),
                    Property(name="pages", data_type=DataType.INT_ARRAY),
                ],
                vector_config=Configure.Vectors.text2vec_transformers(
                    name="content",
                    source_properties=["text"],
                    vectorize_collection_name=False,
                ),
            )
        collection = client.collections.get(name)
        while True:
            result = collection.data.delete_many(
                where=Filter.by_property("document_id").equal(document_id)
            )
            if result.failed or (result.matches and not result.successful):
                raise RuntimeError("Could not clear previous document chunks")
            if not result.matches:
                break

        for position, (chunk_text, pages) in enumerate(chunks):
            collection.data.insert(
                uuid=uuid5(document_uuid, str(position)),
                properties={
                    "text": chunk_text,
                    "set_id": set_id,
                    "document_id": document_id,
                    "filename": filename,
                    "pages": pages,
                },
            )


def delete_set_index(set_id: str) -> None:
    name = _collection_name(set_id)
    with weaviate.connect_to_local() as client:
        if client.collections.exists(name):
            client.collections.delete(name)


def delete_stale_indexes() -> None:
    with weaviate.connect_to_local() as client:
        for name in client.collections.list_all(simple=True):
            if re.fullmatch(r"Intellidoc[0-9a-f]{32}", name):
                client.collections.delete(name)
