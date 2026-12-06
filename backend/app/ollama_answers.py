import http.client
import json
import os
from urllib.parse import urlsplit

from .answer_prompt import answer_input, answer_instructions
from .chat import Draft, GenerationError


class OllamaAnswers:
    def __init__(self, host: str) -> None:
        self.host = host

    def generate(
        self, question: str, history: list[dict], passages: list[dict], *, allow_search: bool
    ) -> Draft:
        model = os.environ.get("INTELLIDOC_OLLAMA_MODEL", "lc32-3.5-9b:latest").strip()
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
                    raise ValueError("Ollama request failed.")
                result = json.loads(response.read())
            finally:
                connection.close()
            if (
                result["done"] is not True
                or result.get("done_reason", "stop") != "stop"
                or result["message"]["role"] != "assistant"
            ):
                raise ValueError("Incomplete Ollama response.")
            return Draft.model_validate_json(result["message"]["content"])
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as exc:
            raise GenerationError("Ollama could not generate an answer.") from exc
