from functools import lru_cache
from threading import Lock

import weaviate

from .config import get_config
from .indexing import _collection_name

_model_lock = Lock()


def reranker_device() -> str:
    import torch

    configured = get_config().reranker_device
    available = torch.cuda.is_available() if configured != "cpu" else False
    if configured == "cuda" and not available:
        raise RuntimeError("CUDA reranker was requested but CUDA is unavailable.")
    return "cuda" if available else "cpu"


@lru_cache(maxsize=1)
def _model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = reranker_device()
    name = "cross-encoder/ms-marco-MiniLM-L6-v2"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device)
    model.eval()
    return tokenizer, model


def _scores(question: str, texts: list[str]) -> list[float]:
    import torch

    with _model_lock:
        tokenizer, model = _model()
        scores = []
        with torch.inference_mode():
            for start in range(0, len(texts), 8):
                batch = texts[start : start + 8]
                inputs = tokenizer(
                    [question] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(model.device)
                scores.extend(model(**inputs).logits.reshape(-1).tolist())
        return scores


def retrieve(set_id: str, question: str) -> dict:
    with weaviate.connect_to_local() as client:
        result = client.collections.get(_collection_name(set_id)).query.hybrid(
            query=question,
            query_properties=["text"],
            target_vector="content",
            alpha=0.5,
            limit=40,
        )
    chunks = []
    seen = set()
    for item in result.objects:
        chunk_id = str(item.uuid)
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        properties = item.properties
        chunks.append(
            {
                "source": {
                    "chunk_id": chunk_id,
                    "document_id": properties["document_id"],
                    "filename": properties["filename"],
                    "pages": properties["pages"],
                },
                "text": properties["text"],
            }
        )
    candidates = [chunk["source"] for chunk in chunks]
    if chunks:
        scores = _scores(question, [chunk["text"] for chunk in chunks])
        if len(scores) != len(chunks):
            raise RuntimeError("Reranker returned an invalid number of scores")
        chunks = [
            chunk
            for _, chunk in sorted(
                zip(scores, chunks), key=lambda pair: pair[0], reverse=True
            )
        ][:10]
    return {"candidates": candidates, "chunks": chunks}
