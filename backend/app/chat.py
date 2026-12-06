from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class DraftPart(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: str
    source_ids: list[str]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    parts: list[DraftPart]
    unanswered: list[str]
    search_query: str | None
    prior_source_ids: list[str] = Field(default_factory=list)


class GenerationError(Exception):
    """A chat failure with a message safe to write to the backend log."""


@contextmanager
def _chat_step(step: str):
    try:
        yield
    except GenerationError as exc:
        raise GenerationError(f"{step}: {exc}") from exc
    except Exception as exc:
        raise GenerationError(f"{step}: {type(exc).__name__}.") from exc


class AnswerGenerator(Protocol):
    def generate(
        self, question: str, history: list[dict], passages: list[dict], *, allow_search: bool
    ) -> Draft: ...


def _resolve_answer(draft: Draft, passages: list[dict], evidence: str) -> dict:
    sources = {item["source"]["chunk_id"]: item["source"] for item in passages}
    if draft.search_query is not None:
        raise GenerationError("The model requested another search when an answer was required.")
    if draft.prior_source_ids:
        raise GenerationError("The answer requested earlier citations outside the planning step.")
    if not (draft.parts or draft.unanswered):
        raise GenerationError("The answer contained neither claims nor unanswered items.")
    if any(not text.strip() for text in draft.unanswered):
        raise GenerationError("Empty unanswered item.")

    parts = []
    for part in draft.parts:
        if not part.text.strip():
            raise GenerationError("A claim was missing its text.")
        if not part.source_ids:
            raise GenerationError("A claim was missing its citations.")
        if any(source_id not in sources for source_id in part.source_ids):
            raise GenerationError("Unknown citation.")
        citations = [sources[source_id] for source_id in dict.fromkeys(part.source_ids)]
        parts.append({"text": part.text, "citations": citations})

    status = "complete"
    if draft.unanswered:
        status = "partial" if parts else "insufficient_evidence"
    return {"status": status, "parts": parts, "unanswered": draft.unanswered, "evidence": evidence}


def _context(passages: list[dict]) -> list[dict]:
    unique = {}
    for passage in passages:
        chunk_id = passage["source"]["chunk_id"]
        if unique.setdefault(chunk_id, passage) != passage:
            raise GenerationError("Conflicting passage identity.")
    return list(unique.values())[:10]


def answer_turn(
    question: str,
    history: list[dict],
    previous: list[dict],
    cited_passages: dict[str, dict],
    generator: AnswerGenerator,
    search: Callable[[str], list[dict]],
) -> tuple[dict, list[dict]]:
    def generate(passages: list[dict], *, allow_search: bool) -> Draft:
        draft = generator.generate(
            question, deepcopy(history), deepcopy(passages), allow_search=allow_search
        )
        return Draft.model_validate(draft)

    query = question
    selected = []
    if history:
        with _chat_step("follow-up planning"):
            probe = generate(previous, allow_search=True)
            if probe.search_query is None and probe.unanswered:
                # shortcut: only the last question supplies context, upgrade if retrieval needs older turns.
                last_question = next(
                    (turn["content"] for turn in reversed(history) if turn.get("role") == "user"),
                    "",
                )
                query = f"{question}\n{last_question}" if last_question else question
                last_answer = history[-1]["content"]
                cited_ids = {
                    citation["chunk_id"]
                    for part in last_answer["parts"]
                    for citation in part["citations"]
                }
                selected = [passage for passage in previous if passage["source"]["chunk_id"] in cited_ids]
                if not selected:
                    selected = previous[:1]
                probe = Draft(parts=[], unanswered=[], search_query=query)
            if probe.search_query is not None:
                if not probe.search_query.strip():
                    raise GenerationError("The search query was blank.")
                if probe.parts or probe.unanswered:
                    raise GenerationError("The model returned a search query together with an answer.")
        if probe.search_query is None:
            with _chat_step("follow-up answer validation"):
                return _resolve_answer(probe, previous, "reused"), previous
        query = probe.search_query
        if probe.prior_source_ids:
            with _chat_step("earlier evidence selection"):
                ids = list(dict.fromkeys(probe.prior_source_ids))
                recent = {p["source"]["chunk_id"]: p for p in previous}
                if len(ids) > 10:
                    raise GenerationError("The model requested more than 10 earlier citations.")
                if any(i not in recent and i not in cited_passages for i in ids):
                    raise GenerationError("The model requested an unknown earlier citation.")
                selected = [recent[i] if i in recent else cited_passages[i] for i in ids]
            if any(i not in recent for i in ids):
                with _chat_step("earlier evidence selection"):
                    previous = _context(selected + previous)
                with _chat_step("recalled answer generation"):
                    recalled_draft = generate(previous, allow_search=False)
                with _chat_step("recalled answer validation"):
                    recalled = _resolve_answer(recalled_draft, previous, "reused")
                if recalled["status"] == "complete":
                    return recalled, previous
                supporting = {
                    source["chunk_id"] for part in recalled["parts"] for source in part["citations"]
                }
                selected = [p for p in previous if p["source"]["chunk_id"] in supporting]

    with _chat_step("passage retrieval"):
        fresh = search(query)
    with _chat_step("evidence selection"):
        # Reserve space for the best new result and the earlier evidence needed for compound questions.
        passages = _context(fresh[:1] + selected + fresh[1:] + previous)
    if passages:
        with _chat_step("answer generation"):
            draft = generate(passages, allow_search=False)
    else:
        draft = Draft(parts=[], unanswered=[question], search_query=None)
    with _chat_step("answer validation"):
        return _resolve_answer(draft, passages, "searched"), passages
