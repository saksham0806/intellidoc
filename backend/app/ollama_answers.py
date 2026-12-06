import http.client
import json
import os
from urllib.parse import urlsplit

from pydantic import ValidationError

from .answer_prompt import answer_input, answer_instructions
from .chat import Draft, GenerationError
from .config import get_config


class OllamaAnswers:
    def __init__(self, host: str) -> None:
        self.host = host

    def generate(
        self, question: str, history: list[dict], passages: list[dict], *, allow_search: bool
    ) -> Draft:
        model = os.environ.get("INTELLIDOC_OLLAMA_MODEL", get_config().ollama_model).strip()
        if not model:
            raise GenerationError("Ollama generation is not configured.")
        try:
            has_scheme = "://" in self.host
            url = urlsplit(self.host if has_scheme else f"http://{self.host}")
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
            ):
                raise ValueError("Invalid Ollama host.")
            connection_type = (
                http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            )
            port = url.port
            if port is None and not has_scheme:
                port = 11434
        except ValueError as exc:
            raise GenerationError("Ollama host is invalid.") from exc

        try:
            connection = connection_type(url.hostname, port, timeout=120)
            try:
                connection.request(
                    "POST",
                    f"{url.path.rstrip('/')}/api/chat",
                    body=json.dumps({
                        "model": model,
                        "stream": False,
                        "format": Draft.model_json_schema(),
                        "messages": [
                            {"role": "system", "content": answer_instructions(allow_search)},
                            {"role": "user", "content": answer_input(question, history, passages)},
                        ],
                    }),
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                if response.status != 200:
                    raise GenerationError(f"Ollama returned HTTP {response.status}.")
                result = json.loads(response.read())
            finally:
                connection.close()
            if result["done"] is not True:
                raise GenerationError("Ollama did not complete the response.")
            if result.get("done_reason", "stop") == "length":
                raise GenerationError("Ollama stopped because the output token limit was reached.")
            if result.get("done_reason", "stop") != "stop":
                raise GenerationError("Ollama stopped for an unexpected reason.")
            if result["message"]["role"] != "assistant":
                raise GenerationError("Ollama returned an unexpected message role.")
            return Draft.model_validate_json(result["message"]["content"])
        except ValidationError as exc:
            errors = exc.errors(include_input=False, include_context=False, include_url=False)
            if any(error["type"] == "json_invalid" for error in errors):
                raise GenerationError("Ollama returned answer content that is not valid JSON.") from exc
            first = errors[0]
            location = first["loc"]
            field = location[0] if location and location[0] in Draft.model_fields else "unknown field"
            raise GenerationError(
                f"Ollama answer schema validation failed ({exc.error_count()} errors; "
                f"field {field}; type {first['type']})."
            ) from exc
        except TimeoutError as exc:
            raise GenerationError("Ollama request timed out.") from exc
        except ConnectionError as exc:
            raise GenerationError("Ollama connection failed.") from exc
        except http.client.HTTPException as exc:
            raise GenerationError("Ollama HTTP communication failed.") from exc
        except OSError as exc:
            raise GenerationError("Ollama request failed.") from exc
        except json.JSONDecodeError as exc:
            raise GenerationError("Ollama returned a response that is not valid JSON.") from exc
        except (ValueError, TypeError, KeyError) as exc:
            raise GenerationError("Ollama returned a malformed response envelope.") from exc
