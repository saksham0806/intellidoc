import logging
import re
import shutil
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from copy import deepcopy
from itertools import chain
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import BinaryIO
from uuid import uuid4

from .chat import AnswerGenerator, GenerationError, answer_turn
from .extraction import DocumentError, extract_chunks
from .indexing import delete_set_index, index_document
from .retrieval import retrieve as retrieve_chunks

logger = logging.getLogger(__name__)

Chunk = tuple[str, list[int]]
Upload = tuple[str, BinaryIO]


class IngestionError(Exception):
    def __init__(
        self, status: int, code: str, message: str, location: str | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.location = location


class IngestionStore:
    def __init__(
        self,
        extract: Callable[[Path], Iterable[Chunk]] = extract_chunks,
        index: Callable[[str, str, str, Iterable[Chunk]], None] = index_document,
        delete_index: Callable[[str], None] = delete_set_index,
        staging_root: Path | None = None,
        answer_generator: AnswerGenerator | None = None,
        cleanup_indexes: Callable[[], None] | None = None,
    ) -> None:
        self._extract = extract
        self._index = index
        self._delete_index = delete_index
        self._root = staging_root or (
            Path(__file__).resolve().parents[2] / "data" / "ingestions"
        )
        self._lock = Lock()
        self._delete_lock = Lock()
        self._chat_lock = Lock()
        self.answer_generator = answer_generator
        self._cleanup_indexes = cleanup_indexes
        self._history: list[dict] = []
        self._passages: list[dict] = []
        self._cited_passages: dict[str, dict] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingestion")
        self._active: dict | None = None
        self._futures: list[Future] = []
        self._deleting = False
        self._index_attempted = False

    def _snapshot(self) -> dict:
        assert self._active is not None
        documents = deepcopy(self._active["documents"])
        if self._deleting:
            for document in documents:
                document.update(
                    status="failed",
                    error={
                        "code": "deletion_pending",
                        "message": "Deletion is pending. Retry DELETE to clear this set.",
                    },
                )
        statuses = {document["status"] for document in documents}
        if "failed" in statuses:
            status = "failed"
        elif "processing" in statuses:
            status = "processing"
        else:
            status = "ready"
        return {"set_id": self._active["set_id"], "status": status, "documents": documents}

    def _get(self, set_id: str) -> dict:
        if self._active is None or self._active["set_id"] != set_id:
            raise IngestionError(404, "not_found", "Ingestion set not found.")
        return self._active

    def _stage(self, directory: Path, upload: Upload) -> Path:
        path = directory / f"{uuid4().hex}.pdf"
        try:
            with path.open("xb") as target:
                shutil.copyfileobj(upload[1], target)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return path

    def create(self, files: list[Upload]) -> dict:
        with self._lock:
            if self._active is not None:
                location = f"/api/ingestions/{self._active['set_id']}"
                raise IngestionError(
                    409, "active_set", "An ingestion set is already active.", location
                )
            if not files:
                raise IngestionError(422, "invalid_request", "At least one PDF is required.")
            set_id = uuid4().hex
            directory = self._root / set_id
            directory_created = False
            try:
                if self._cleanup_indexes is not None:
                    self._cleanup_indexes()
                    if self._root.exists():
                        for child in self._root.iterdir():
                            if (
                                re.fullmatch(r"[0-9a-f]{32}", child.name)
                                and child.is_dir()
                                and not child.is_symlink()
                            ):
                                shutil.rmtree(child)
                    self._cleanup_indexes = None
                directory.mkdir(parents=True)
                directory_created = True
                staged = [
                    (name, self._stage(directory, (name, stream))) for name, stream in files
                ]
                documents = [
                    {
                        "document_id": uuid4().hex,
                        "filename": name,
                        "status": "processing",
                        "error": None,
                    }
                    for name, _ in staged
                ]
                self._active = {"set_id": set_id, "documents": documents}
                self._deleting = False
                self._index_attempted = False
                snapshot = self._snapshot()
                self._futures = [
                    self._executor.submit(
                        self._process_batch, set_id, documents, [path for _, path in staged]
                    )
                ]
                return snapshot
            except Exception as exc:
                self._active = None
                if directory_created:
                    shutil.rmtree(directory, ignore_errors=True)
                raise IngestionError(503, "unavailable", "Could not accept the PDF set.") from exc

    def status(self, set_id: str) -> dict:
        with self._lock:
            self._get(set_id)
            return self._snapshot()

    def retrieve(self, set_id: str, question: str) -> dict:
        with self._delete_lock:
            with self._lock:
                self._get(set_id)
                if self._snapshot()["status"] != "ready":
                    raise IngestionError(409, "conflict", "The ingestion set is not ready.")
            try:
                return retrieve_chunks(set_id, question)
            except Exception as exc:
                logger.exception("Retrieval failed")
                raise IngestionError(503, "unavailable", "Retrieval is unavailable.") from exc

    def chat(self, set_id: str, question: str) -> dict:
        with self._lock:
            self._get(set_id)
        if not self._chat_lock.acquire(blocking=False):
            raise IngestionError(409, "conflict", "Another chat is in progress.")
        try:
            with self._delete_lock:
                with self._lock:
                    self._get(set_id)
                    if self._snapshot()["status"] != "ready":
                        raise IngestionError(409, "conflict", "The ingestion set is not ready.")
                started = monotonic()
                turn = len(self._history) // 2 + 1
                try:
                    if self.answer_generator is None:
                        raise GenerationError("answer generation: No provider is configured.")
                    result, passages = answer_turn(
                        question,
                        self._history,
                        self._passages,
                        self._cited_passages,
                        self.answer_generator,
                        lambda query: retrieve_chunks(set_id, query)["chunks"],
                    )
                    cited_ids = {
                        source["chunk_id"] for part in result["parts"] for source in part["citations"]
                    }
                    self._cited_passages.update(
                        (p["source"]["chunk_id"], p) for p in passages if p["source"]["chunk_id"] in cited_ids
                    )
                    self._history.extend([
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": deepcopy(result)},
                    ])
                    self._passages = passages
                    return result
                except Exception as exc:
                    reason = str(exc) if isinstance(exc, GenerationError) else type(exc).__name__
                    logger.warning(
                        "Chat failed set_id=%s turn=%d elapsed=%.2fs: %s",
                        set_id, turn, monotonic() - started, reason,
                    )
                    raise IngestionError(503, "unavailable", "Chat is unavailable.") from exc
        finally:
            self._chat_lock.release()

    def replace(self, set_id: str, document_id: str, file: Upload) -> dict:
        with self._lock:
            active = self._get(set_id)
            document = next(
                (item for item in active["documents"] if item["document_id"] == document_id),
                None,
            )
            if document is None:
                raise IngestionError(404, "not_found", "Document not found.")
            if self._deleting or document["status"] != "failed":
                raise IngestionError(409, "conflict", "Only a failed document can be replaced.")
            path = None
            previous = document.copy()
            try:
                path = self._stage(self._root / set_id, file)
                document.update(filename=file[0], status="processing", error=None)
                snapshot = self._snapshot()
                self._futures.append(
                    self._executor.submit(self._process_batch, set_id, [document], [path])
                )
                return snapshot
            except Exception as exc:
                document.update(previous)
                if path is not None:
                    path.unlink(missing_ok=True)
                raise IngestionError(503, "unavailable", "Could not accept the replacement PDF.") from exc

    def _process_batch(
        self, set_id: str, documents: list[dict], paths: list[Path]
    ) -> None:
        for document, path in zip(documents, paths):
            try:
                chunks = iter(self._extract(path))
                try:
                    first_chunk = next(chunks)
                except StopIteration as exc:
                    raise DocumentError(
                        "no_searchable_text", "Upload a searchable PDF with extractable text."
                    ) from exc
                with self._lock:
                    self._index_attempted = True
                self._index(
                    set_id,
                    document["document_id"],
                    document["filename"],
                    chain((first_chunk,), chunks),
                )
                with self._lock:
                    document.update(status="ready", error=None)
            except DocumentError as exc:
                with self._lock:
                    document.update(
                        status="failed", error={"code": exc.code, "message": exc.message}
                    )
            except Exception:
                logger.exception("PDF ingestion failed")
                with self._lock:
                    document.update(
                        status="failed",
                        error={
                            "code": "processing_failed",
                            "message": "Processing failed. Check local services and replace this PDF to retry.",
                        },
                    )
            finally:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove staged PDF")

    def delete(self, set_id: str) -> None:
        with self._delete_lock:
            with self._lock:
                self._get(set_id)
                self._deleting = True
                futures = list(self._futures)
            wait(futures)
            try:
                directory = self._root / set_id
                if directory.exists():
                    shutil.rmtree(directory)
                if self._index_attempted:
                    self._delete_index(set_id)
            except Exception as exc:
                raise IngestionError(
                    503, "unavailable", "Could not clear the ingestion set. Retry deletion."
                ) from exc
            with self._lock:
                self._active = None
                self._futures = []
                self._history = []
                self._passages = []
                self._cited_passages = {}
                self._deleting = False
                self._index_attempted = False

    def close(self) -> None:
        try:
            with self._lock:
                set_id = self._active["set_id"] if self._active is not None else None
            if set_id is not None:
                try:
                    self.delete(set_id)
                except IngestionError:
                    logger.exception("Could not clear ingestion set during shutdown")
        finally:
            self._executor.shutdown(wait=True)
