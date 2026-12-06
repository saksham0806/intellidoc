import os
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from python_multipart.multipart import parse_options_header
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .config import get_config
from .ingestion import IngestionError

router = APIRouter()


_QUESTION_BODY = {
    "requestBody": {
        "required": True,
        "content": {"application/json": {"schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["question"],
            "properties": {"question": {"type": "string", "minLength": 1, "pattern": "\\S"}},
        }}},
    }
}


async def _read_question(request: Request) -> str:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        raise IngestionError(422, "invalid_request", "Provide a valid question.")
    try:
        body = await request.json()
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise IngestionError(422, "invalid_request", "Provide a valid question.")
    if (
        not isinstance(body, dict)
        or set(body) != {"question"}
        or not isinstance(body["question"], str)
        or not body["question"].strip()
    ):
        raise IngestionError(422, "invalid_request", "Provide a valid question.")
    return body["question"]


@router.post("/api/ingestions/{set_id}/retrieve", openapi_extra=_QUESTION_BODY)
async def retrieve(request: Request, set_id: str) -> dict[str, Any]:
    question = await _read_question(request)
    return await run_in_threadpool(request.app.state.ingestions.retrieve, set_id, question)


@router.post("/api/ingestions/{set_id}/chat", operation_id="chat", openapi_extra=_QUESTION_BODY)
async def chat(request: Request, set_id: str) -> dict[str, Any]:
    question = await _read_question(request)
    return await run_in_threadpool(request.app.state.ingestions.chat, set_id, question)


async def ingestion_error_handler(request: Request, exc: IngestionError) -> JSONResponse:
    headers = {"Location": exc.location} if exc.location else None
    return JSONResponse(
        status_code=exc.status,
        content={"code": exc.code, "message": exc.message},
        headers=headers,
    )


class _CompleteMultipartParser(MultiPartParser):
    complete = False

    def on_headers_finished(self) -> None:
        disposition, _ = parse_options_header(self._current_part.content_disposition)
        if disposition.lower() != b"form-data":
            raise MultiPartException("Invalid content disposition.")
        super().on_headers_finished()

    def on_end(self) -> None:
        self.complete = True


async def _upload_form(request: Request, field: str, multiple: bool) -> FormData:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "multipart/form-data":
        raise IngestionError(422, "invalid_request", "Expected multipart form data.")

    try:
        limit = int(os.environ.get("INTELLIDOC_MAX_UPLOAD_BYTES", str(get_config().max_upload_bytes)))
        if limit <= 0:
            raise ValueError("Upload limit must be positive.")
    except ValueError as exc:
        raise IngestionError(503, "unavailable", "Upload limit is not configured correctly.") from exc

    async def limited_stream() -> AsyncGenerator[bytes, None]:
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise IngestionError(413, "too_large", "Upload exceeds the configured limit.")
            yield chunk

    parser = _CompleteMultipartParser(request.headers, limited_stream())
    try:
        form = await parser.parse()
    except MultiPartException as exc:
        raise IngestionError(422, "invalid_request", "Invalid multipart form data.") from exc
    except OSError as exc:
        raise IngestionError(503, "unavailable", "Could not stage the upload.") from exc

    values = form.getlist(field)
    if (
        not parser.complete
        or not values
        or (not multiple and len(values) != 1)
        or len(form.multi_items()) != len(values)
        or any(not isinstance(value, UploadFile) for value in values)
    ):
        await form.close()
        raise IngestionError(422, "invalid_request", "Provide the requested PDF file(s).")

    for value in values:
        assert isinstance(value, UploadFile)
        filename = (value.filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
        if filename in {"", ".", ".."} or any(
            ord(char) < 32 or ord(char) == 127 for char in filename
        ):
            await form.close()
            raise IngestionError(422, "invalid_request", "Each PDF requires a filename.")
        if (value.content_type or "").split(";", 1)[0].strip().lower() != "application/pdf":
            await form.close()
            raise IngestionError(415, "unsupported_media", "Each upload must be a PDF.")
        value.filename = filename
    return form


@router.post(
    "/api/ingestions",
    status_code=202,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"multipart/form-data": {"schema": {
                "type": "object",
                "required": ["files"],
                "properties": {"files": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string", "format": "binary"},
                }},
            }}},
        }
    },
)
async def create_ingestion(request: Request) -> JSONResponse:
    form = await _upload_form(request, "files", multiple=True)
    try:
        files = [(item.filename, item.file) for item in form.getlist("files")]
        result: dict[str, Any] = await run_in_threadpool(request.app.state.ingestions.create, files)
    finally:
        await form.close()
    return JSONResponse(
        result, status_code=202, headers={"Location": f"/api/ingestions/{result['set_id']}"}
    )


@router.get("/api/ingestions/{set_id}")
async def get_ingestion(request: Request, set_id: str) -> dict[str, Any]:
    return await run_in_threadpool(request.app.state.ingestions.status, set_id)


@router.put(
    "/api/ingestions/{set_id}/documents/{document_id}",
    status_code=202,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"multipart/form-data": {"schema": {
                "type": "object",
                "required": ["file"],
                "properties": {"file": {"type": "string", "format": "binary"}},
            }}},
        }
    },
)
async def replace_document(request: Request, set_id: str, document_id: str) -> JSONResponse:
    form = await _upload_form(request, "file", multiple=False)
    try:
        item = form["file"]
        result = await run_in_threadpool(
            request.app.state.ingestions.replace, set_id, document_id, (item.filename, item.file)
        )
    finally:
        await form.close()
    return JSONResponse(result, status_code=202)


@router.delete("/api/ingestions/{set_id}", status_code=204)
async def delete_ingestion(request: Request, set_id: str) -> Response:
    await run_in_threadpool(request.app.state.ingestions.delete, set_id)
    return Response(status_code=204)
