import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.ingestion import IngestionError
from app import ingestion_api
from app.ingestion_api import ingestion_error_handler, router


class FakeIngestions:
    def __init__(self) -> None:
        self.saved = []
        self.active = False

    def create(self, files):
        if self.active:
            raise IngestionError(409, "conflict", "A set is active.", "/api/ingestions/set")
        self.saved = [(name, stream.read()) for name, stream in files]
        self.active = True
        return {"set_id": "set", "status": "processing", "documents": []}

    def status(self, set_id):
        if not self.active or set_id != "set":
            raise IngestionError(404, "not_found", "Set not found.")
        return {"set_id": "set", "status": "failed", "documents": []}

    def replace(self, set_id, document_id, file):
        self.status(set_id)
        self.saved = [(file[0], file[1].read())]
        return {"set_id": set_id, "status": "processing", "documents": []}

    def delete(self, set_id):
        self.status(set_id)
        self.active = False


@pytest.mark.parametrize("override", [None, "1", ""])
def test_upload_limit_uses_config_and_environment(monkeypatch, override):
    monkeypatch.setattr(ingestion_api, "get_config", lambda: SimpleNamespace(max_upload_bytes=2))
    if override is None:
        monkeypatch.delenv("INTELLIDOC_MAX_UPLOAD_BYTES", raising=False)
    else:
        monkeypatch.setenv("INTELLIDOC_MAX_UPLOAD_BYTES", override)

    async def receive():
        return {"type": "http.request", "body": b"ok", "more_body": False}

    request = Request({"type": "http", "method": "POST", "headers": [
        (b"content-type", b"multipart/form-data; boundary=test")
    ]}, receive)
    with pytest.raises(IngestionError) as error:
        asyncio.run(ingestion_api._upload_form(request, "files", True))
    assert error.value.status == (503 if override == "" else 413 if override == "1" else 422)


def make_client():
    app = FastAPI()
    app.state.ingestions = FakeIngestions()
    app.include_router(router)
    app.add_exception_handler(IngestionError, ingestion_error_handler)
    return TestClient(app), app.state.ingestions


def test_upload_poll_replace_delete():
    client, store = make_client()
    with client:
        response = client.post(
            "/api/ingestions",
            files=[
                ("files", ("../one.pdf", b"bad pdf accepted for processing", "application/pdf")),
                ("files", ("two.pdf", b"two", "application/pdf")),
            ],
        )
        assert response.status_code == 202
        assert response.headers["location"] == "/api/ingestions/set"
        assert store.saved == [("one.pdf", b"bad pdf accepted for processing"), ("two.pdf", b"two")]
        assert client.get("/api/ingestions/set").json()["status"] == "failed"
        conflict = client.post("/api/ingestions", files={"files": ("x.pdf", b"x", "application/pdf")})
        assert conflict.status_code == 409
        assert conflict.headers["location"] == "/api/ingestions/set"
        response = client.put(
            "/api/ingestions/set/documents/doc",
            files={"file": ("replacement.pdf", b"replacement", "application/pdf")},
        )
        assert response.status_code == 202
        assert store.saved == [("replacement.pdf", b"replacement")]
        assert client.delete("/api/ingestions/set").status_code == 204
        assert client.get("/api/ingestions/set").status_code == 404


def test_invalid_batch_does_not_change_set():
    client, store = make_client()
    with client:
        assert client.post("/api/ingestions").status_code == 422
        assert client.post(
            "/api/ingestions",
            files=[("files", ("one.pdf", b"one", "application/pdf")),
                   ("files", ("two.txt", b"two", "text/plain"))],
        ).status_code == 415
        assert not store.active
        assert client.post(
            "/api/ingestions",
            content=b'--boundary\r\nContent-Disposition: form-data; name="files"; filename="x.pdf"\r\nContent-Type: application/pdf\r\n\r\nunfinished',
            headers={"content-type": "multipart/form-data; boundary=boundary"},
        ).status_code == 422
        assert not store.active


def test_upload_limit_counts_stream_without_content_length(monkeypatch):
    monkeypatch.setenv("INTELLIDOC_MAX_UPLOAD_BYTES", "20")
    client, store = make_client()
    with client:
        response = client.post(
            "/api/ingestions",
            content=iter([b"--boundary\r\n", b"Content-Disposition: form-data\r\n"]),
            headers={"content-type": "multipart/form-data; boundary=boundary"},
        )
    assert response.status_code == 413
    assert response.json()["code"] == "too_large"
    assert not store.active


def test_multipart_requires_form_data_disposition():
    client, store = make_client()
    with client:
        response = client.post(
            "/api/ingestions",
            content=(
                b'--boundary\r\nContent-Disposition: attachment; name="files"; '
                b'filename="x.pdf"\r\nContent-Type: application/pdf\r\n\r\n'
                b"pdf\r\n--boundary--\r\n"
            ),
            headers={"content-type": "multipart/form-data; boundary=boundary"},
        )
    assert response.status_code == 422
    assert not store.active


def test_invalid_upload_limit_returns_unavailable(monkeypatch):
    client, store = make_client()
    with client:
        for limit in ("invalid", "0", "-1"):
            monkeypatch.setenv("INTELLIDOC_MAX_UPLOAD_BYTES", limit)
            response = client.post(
                "/api/ingestions", files={"files": ("x.pdf", b"pdf", "application/pdf")}
            )
            assert response.status_code == 503
            assert response.json()["code"] == "unavailable"
    assert not store.active


def test_upload_staging_failure_returns_unavailable(monkeypatch):
    def fail_staging(*args, **kwargs):
        raise OSError("No space left")

    monkeypatch.setattr("starlette.formparsers.SpooledTemporaryFile", fail_staging)
    client, store = make_client()
    with client:
        response = client.post(
            "/api/ingestions", files={"files": ("x.pdf", b"pdf", "application/pdf")}
        )
    assert response.status_code == 503
    assert response.json()["code"] == "unavailable"
    assert not store.active
