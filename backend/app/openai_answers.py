import os

from openai import OpenAI, OpenAIError

from .answer_prompt import answer_input, answer_instructions
from .chat import Draft, GenerationError
from .config import get_config


class OpenAIAnswers:
    def generate(
        self, question: str, history: list[dict], passages: list[dict], *, allow_search: bool
    ) -> Draft:
        model = os.environ.get("INTELLIDOC_OPENAI_MODEL", get_config().openai_model).strip()
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not model or not api_key:
            raise GenerationError("OpenAI generation is not configured.")

        try:
            with OpenAI(api_key=api_key, timeout=60.0, max_retries=0) as client:
                response = client.responses.parse(
                    model=model,
                    instructions=answer_instructions(allow_search),
                    input=answer_input(question, history, passages),
                    text_format=Draft,
                    store=False,
                )
        except (OpenAIError, ValueError) as exc:
            raise GenerationError("OpenAI could not generate an answer.") from exc

        if response.status != "completed" or not isinstance(response.output_parsed, Draft):
            raise GenerationError("OpenAI did not return a complete answer.")
        return response.output_parsed
