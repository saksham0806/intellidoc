import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI

from .indexing import delete_stale_indexes
from .ingestion import IngestionError, IngestionStore
from .ingestion_api import ingestion_error_handler, router
from .ollama_answers import OllamaAnswers
from .openai_answers import OpenAIAnswers


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    host = os.environ.get("OLLAMA_HOST", "").strip()
    generator = OllamaAnswers(host) if host else OpenAIAnswers()
    store = IngestionStore(answer_generator=generator, cleanup_indexes=delete_stale_indexes)
    app.state.ingestions = store
    try:
        yield
    finally:
        store.close()


app = FastAPI(title="IntelliDoc", lifespan=lifespan)
app.include_router(router)
app.add_exception_handler(IngestionError, ingestion_error_handler)


@app.get("/api/health")
def health() -> dict[str, Literal["ok"]]:
    return {"status": "ok"}
