import json
from types import SimpleNamespace

import pytest
from openai import OpenAIError

# isort: split
from app import openai_answers
from app.chat import Draft, DraftPart, GenerationError


@pytest.fixture
def fake_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("INTELLIDOC_OPENAI_MODEL", "test-model")
    calls = []
    result = SimpleNamespace(status="completed", output_parsed=None)

    class Client:
        def __init__(self, *, api_key, timeout, max_retries):
            assert api_key == "test-key"
            assert timeout == 60.0 and max_retries == 0
            self.responses = self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def parse(self, **kwargs):
            calls.append(kwargs)
            if isinstance(result.output_parsed, Exception):
                raise result.output_parsed
            return result

    monkeypatch.setattr(openai_answers, "OpenAI", Client)
    return result, calls


def test_complete_answer_carries_context_and_sources(fake_openai):
    result, calls = fake_openai
    result.output_parsed = Draft(
        parts=[DraftPart(text="File form A.", source_ids=["chunk-1"])],
        unanswered=[],
        search_query=None,
    )
    history = [{"role": "user", "content": "What is required?"}]
    passages = [{"source": {"chunk_id": "chunk-1"}, "text": "File form A."}]

    draft = openai_answers.OpenAIAnswers().generate(
        "Summarize that", history, passages, allow_search=True
    )

    assert draft.parts[0].source_ids == ["chunk-1"]
    assert draft.parts[0].text == "File form A."
    assert draft.unanswered == []
    assert draft.search_query is None
    assert json.loads(calls[0]["input"]) == {
        "question": "Summarize that",
        "history": history,
        "passages": passages,
    }
    assert calls[0]["model"] == "test-model"
    assert calls[0]["store"] is False
    assert calls[0]["text_format"] is Draft


def test_openai_model_configuration_and_environment_precedence(monkeypatch, fake_openai):
    result, calls = fake_openai
    result.output_parsed = Draft(parts=[], unanswered=["Not found"], search_query=None)
    monkeypatch.setattr(openai_answers, "get_config", lambda: SimpleNamespace(openai_model="configured-model"))
    monkeypatch.delenv("INTELLIDOC_OPENAI_MODEL", raising=False)
    openai_answers.OpenAIAnswers().generate("q", [], [], allow_search=False)
    assert calls[-1]["model"] == "configured-model"
    monkeypatch.setenv("INTELLIDOC_OPENAI_MODEL", "env-model")
    openai_answers.OpenAIAnswers().generate("q", [], [], allow_search=False)
    assert calls[-1]["model"] == "env-model"
    monkeypatch.setenv("INTELLIDOC_OPENAI_MODEL", "")
    with pytest.raises(GenerationError):
        openai_answers.OpenAIAnswers().generate("q", [], [], allow_search=False)


def test_search_query_and_partial_answer_are_preserved(fake_openai):
    result, _ = fake_openai
    provider = openai_answers.OpenAIAnswers()
    result.output_parsed = Draft(
        parts=[], unanswered=[], search_query="When is form A due?"
    )
    search = provider.generate("When is it due?", [], [], allow_search=True)
    assert search.search_query == "When is form A due?"
    assert search.parts == []
    assert search.unanswered == []

    result.output_parsed = Draft(
        parts=[DraftPart(text="File form A.", source_ids=["chunk-1"])],
        unanswered=["The deadline is not established."],
        search_query=None,
    )
    final = provider.generate("What form and deadline?", [], [], allow_search=False)
    assert final.parts[0].source_ids == ["chunk-1"]
    assert final.unanswered == ["The deadline is not established."]


@pytest.mark.parametrize("missing", ["OPENAI_API_KEY", "INTELLIDOC_OPENAI_MODEL"])
def test_missing_configuration_fails_only_on_generation(monkeypatch, missing):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("INTELLIDOC_OPENAI_MODEL", "test-model")
    monkeypatch.delenv(missing)
    provider = openai_answers.OpenAIAnswers()
    with pytest.raises(GenerationError):
        provider.generate("question", [], [], allow_search=False)


@pytest.mark.parametrize(
    ("status", "parsed"),
    [("incomplete", None), ("completed", None), ("completed", {"parts": []})],
)
def test_incomplete_refused_or_malformed_response_fails(fake_openai, status, parsed):
    result, _ = fake_openai
    result.status = status
    result.output_parsed = parsed
    with pytest.raises(GenerationError):
        openai_answers.OpenAIAnswers().generate("question", [], [], allow_search=False)


def test_sdk_failure_is_translated_without_exposing_details(fake_openai):
    result, _ = fake_openai
    result.output_parsed = OpenAIError("private provider detail")
    with pytest.raises(GenerationError) as exc:
        openai_answers.OpenAIAnswers().generate("question", [], [], allow_search=False)
    assert "private provider detail" not in str(exc.value)
