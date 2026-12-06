import http.client
import json
import asyncio
from functools import partial
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.chat import Draft, GenerationError
from app.ingestion import IngestionStore
from app.main import app
from app.ollama_answers import OllamaAnswers


@pytest.mark.parametrize(
    ("provider", "env_host", "config_host", "expected_type", "expected_host"),
    [
        ("auto", None, "", "OpenAIAnswers", None),
        ("auto", None, "http://configured:11434", "OllamaAnswers", "http://configured:11434"),
        ("auto", "", "http://configured:11434", "OpenAIAnswers", None),
        ("ollama", None, "", "OllamaAnswers", "http://localhost:11434"),
        ("ollama", "http://env:11434", "http://configured:11434", "OllamaAnswers", "http://env:11434"),
        ("openai", "http://env:11434", "http://configured:11434", "OpenAIAnswers", None),
    ],
)
def test_provider_configuration_and_environment_precedence(
    monkeypatch, provider, env_host, config_host, expected_type, expected_host
):
    import app.main as main

    if env_host is None:
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_HOST", env_host)
    monkeypatch.setattr(main, "get_config", lambda: SimpleNamespace(
        chat_provider=provider, ollama_host=config_host, reranker_device="auto"
    ))

    class Store:
        def __init__(self, *, answer_generator, cleanup_indexes):
            self.answer_generator = answer_generator

        def close(self):
            pass

    monkeypatch.setattr(main, "IngestionStore", Store)

    async def check():
        async with main.lifespan(main.app):
            generator = main.app.state.ingestions.answer_generator
            assert type(generator).__name__ == expected_type
            if expected_host is not None:
                assert generator.host == expected_host

    asyncio.run(check())


def test_explicit_cuda_is_checked_before_startup(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main, "get_config", lambda: SimpleNamespace(
        chat_provider="auto", ollama_host="", reranker_device="cuda"
    ))
    monkeypatch.setattr(main, "reranker_device", lambda: (_ for _ in ()).throw(
        RuntimeError("CUDA reranker was requested but CUDA is unavailable.")
    ))

    async def check():
        async with main.lifespan(main.app):
            raise AssertionError("Startup must fail when CUDA is unavailable")

    with pytest.raises(RuntimeError, match="CUDA.*unavailable"):
        asyncio.run(check())


def test_ollama_model_configuration_and_environment_precedence(monkeypatch, ollama_http):
    from app import ollama_answers

    calls, _ = ollama_http
    monkeypatch.setattr(ollama_answers, "get_config", lambda: SimpleNamespace(ollama_model="configured:model"))
    monkeypatch.delenv("INTELLIDOC_OLLAMA_MODEL", raising=False)
    OllamaAnswers("localhost").generate("q", [], [], allow_search=False)
    assert calls[-1]["body"]["model"] == "configured:model"
    monkeypatch.setenv("INTELLIDOC_OLLAMA_MODEL", "env:model")
    OllamaAnswers("localhost").generate("q", [], [], allow_search=False)
    assert calls[-1]["body"]["model"] == "env:model"
    monkeypatch.setenv("INTELLIDOC_OLLAMA_MODEL", "")
    with pytest.raises(GenerationError):
        OllamaAnswers("localhost").generate("q", [], [], allow_search=False)


def test_startup_selects_ollama_without_openai_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("app.main.IngestionStore", partial(
        IngestionStore, staging_root=tmp_path, cleanup_indexes=lambda: None,
    ))
    with TestClient(app) as client:
        assert type(client.app.state.ingestions.answer_generator).__name__ == "OllamaAnswers"


@pytest.mark.parametrize("host", [None, "", "   "])
def test_startup_selects_openai_without_ollama_host(monkeypatch, tmp_path, host):
    if host is None:
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_HOST", host)
    monkeypatch.setattr("app.main.IngestionStore", partial(
        IngestionStore, staging_root=tmp_path, cleanup_indexes=lambda: None,
    ))
    with TestClient(app) as client:
        assert type(client.app.state.ingestions.answer_generator).__name__ == "OpenAIAnswers"


@pytest.fixture
def ollama_http(monkeypatch):
    calls = []
    result = {"status": 200, "done": True, "done_reason": "stop", "role": "assistant",
              "content": json.dumps({"parts": [{"text": "File A.", "source_ids": ["a"]}],
                                     "unanswered": [], "search_query": None,
                                     "prior_source_ids": []})}

    class Connection:
        def __init__(self, host, port, timeout):
            calls.append({"host": host, "port": port, "timeout": timeout})

        def request(self, method, path, body, headers):
            calls[-1].update(method=method, path=path, body=json.loads(body), headers=headers)

        def getresponse(self):
            return self

        @property
        def status(self):
            return result["status"]

        def read(self):
            if "raw" in result:
                return result["raw"]
            body = {"done": result["done"],
                    "message": {"role": result["role"], "content": result["content"]}}
            if "done_reason" in result:
                body["done_reason"] = result["done_reason"]
            return json.dumps(body).encode()

        def close(self):
            pass

    monkeypatch.setattr("app.ollama_answers.http.client.HTTPConnection", Connection)
    monkeypatch.setattr("app.ollama_answers.http.client.HTTPSConnection", Connection)
    return calls, result


def test_ollama_endpoint_uses_context_and_citations(monkeypatch, tmp_path, ollama_http, caplog):
    calls, result = ollama_http
    monkeypatch.setenv("OLLAMA_HOST", "localhost:11434")
    monkeypatch.setenv("OPENAI_API_KEY", "ignored")
    monkeypatch.setenv("INTELLIDOC_OLLAMA_MODEL", " model:tag ")
    monkeypatch.setattr("app.main.IngestionStore", partial(
        IngestionStore, extract=lambda _: [("File A.", [2])], index=lambda *args: None,
        delete_index=lambda _: None, staging_root=tmp_path, cleanup_indexes=lambda: None,
    ))
    monkeypatch.setattr("app.main.delete_stale_indexes", lambda: None)
    source = {"chunk_id": "a", "document_id": "doc", "filename": "file.pdf", "pages": [2]}
    searches = []

    def search(set_id, question):
        searches.append(question)
        return {"candidates": [source], "chunks": [{"source": source, "text": "File A."}]}

    monkeypatch.setattr("app.ingestion.retrieve_chunks", search)
    with TestClient(app) as client:
        created = client.post("/api/ingestions", files={
            "files": ("file.pdf", b"pdf", "application/pdf")
        })
        client.app.state.ingestions._futures[0].result(timeout=5)
        url = created.headers["location"] + "/chat"
        assert client.post(url, json={"question": "What?"}).json()["parts"] == [
            {"text": "File A.", "citations": [source]}
        ]
        assert client.post(url, json={"question": "Shorter?"}).json()["evidence"] == "reused"
        result["status"] = 503
        assert client.post(url, json={"question": "Failed?"}).status_code == 503
        assert "Ollama returned HTTP 503." in caplog.text
        result["status"] = 200
        original_content = result["content"]
        result["content"] = json.dumps({"parts": [{"text": "Private answer", "source_ids": ["unknown"]}],
                                        "unanswered": [], "search_query": None,
                                        "prior_source_ids": []})
        assert client.post(url, json={"question": "Private question?"}).status_code == 503
        assert "Unknown citation." in caplog.text
        assert "Private question?" not in caplog.text
        assert "Private answer" not in caplog.text
        result["content"] = original_content
        assert client.post(url, json={"question": "Retry?"}).status_code == 200
        assert searches == ["What?"]
    assert calls[0]["host"] == "localhost"
    assert calls[0]["port"] == 11434
    assert calls[0]["method"] == "POST"
    assert calls[0]["path"] == "/api/chat"
    assert calls[0]["body"]["model"] == "model:tag"
    assert calls[0]["body"]["stream"] is False
    assert calls[0]["body"]["format"] == Draft.model_json_schema()
    context = json.loads(calls[1]["body"]["messages"][1]["content"])
    assert context["question"] == "Shorter?"
    assert len(context["history"]) == 2
    assert context["passages"][0]["source"] == source
    assert "search_query" in calls[1]["body"]["messages"][0]["content"]
    retry_context = json.loads(calls[4]["body"]["messages"][1]["content"])
    assert len(retry_context["history"]) == 4


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("status", 503, "Ollama returned HTTP 503."),
     ("done", False, "Ollama did not complete the response."),
     ("done_reason", "length", "Ollama stopped because the output token limit was reached."),
     ("done_reason", "private reason", "Ollama stopped for an unexpected reason."),
     ("role", "user", "Ollama returned an unexpected message role."),
     ("content", "bad json", "Ollama returned answer content that is not valid JSON."),
     ("content", "{}", "Ollama answer schema validation failed (3 errors; field parts; type missing)."),
     ("content", '{"parts": [], "unanswered": [], "search_query": null, "private key": 1}',
      "Ollama answer schema validation failed (1 errors; field unknown field; type extra_forbidden)."),
     ("raw", b"bad json", "Ollama returned a response that is not valid JSON."),
     ("raw", b"{}", "Ollama returned a malformed response envelope.")],
)
def test_invalid_ollama_response_is_translated(monkeypatch, ollama_http, field, value, message):
    _, result = ollama_http
    result[field] = value
    monkeypatch.delenv("INTELLIDOC_OLLAMA_MODEL", raising=False)
    with pytest.raises(GenerationError) as error:
        OllamaAnswers("http://localhost:11434").generate("q", [], [], allow_search=False)
    assert str(error.value) == message


def test_host_validation_default_model_and_transport_failure(monkeypatch, ollama_http):
    calls, result = ollama_http
    monkeypatch.delenv("INTELLIDOC_OLLAMA_MODEL", raising=False)
    OllamaAnswers("https://example.test/base/").generate("q", [], [], allow_search=False)
    assert calls[0]["body"]["model"] == "lc32-3.5-9b:latest"
    assert calls[0]["path"] == "/base/api/chat"
    del result["done_reason"]
    OllamaAnswers("localhost").generate("q", [], [], allow_search=False)
    assert calls[1]["host"] == "localhost"
    assert calls[1]["port"] == 11434
    for host in ("file:///tmp/x", "http://user:secret@host", "http://host?token=secret"):
        with pytest.raises(GenerationError):
            OllamaAnswers(host).generate("q", [], [], allow_search=False)

    for failure, message in [
        (TimeoutError("private detail"), "Ollama request timed out."),
        (ConnectionError("private detail"), "Ollama connection failed."),
        (OSError("private detail"), "Ollama request failed."),
        (http.client.HTTPException("private detail"), "Ollama HTTP communication failed."),
    ]:
        def unavailable(*args, **kwargs):
            raise failure

        monkeypatch.setattr("app.ollama_answers.http.client.HTTPConnection", unavailable)
        with pytest.raises(GenerationError) as error:
            OllamaAnswers("localhost:11434").generate("q", [], [], allow_search=False)
        assert str(error.value) == message
        assert "private detail" not in str(error.value)
