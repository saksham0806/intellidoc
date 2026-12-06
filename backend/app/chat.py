from collections.abc import Callable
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
    pass


class AnswerGenerator(Protocol):
    def generate(
        self, question: str, history: list[dict], passages: list[dict], *, allow_search: bool
    ) -> Draft: ...


def _resolve_answer(draft: Draft, passages: list[dict], evidence: str) -> dict:
    sources = {item["source"]["chunk_id"]: item["source"] for item in passages}
    if draft.search_query is not None or draft.prior_source_ids or not (draft.parts or draft.unanswered):
        raise GenerationError("Expected an answer.")
    if any(not text.strip() for text in draft.unanswered):
        raise GenerationError("Empty unanswered item.")

    parts = []
    for part in draft.parts:
        if not part.text.strip() or not part.source_ids:
            raise GenerationError("Every claim needs text and a citation.")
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
        probe = generate(previous, allow_search=True)
        if probe.search_query is None:
            if probe.unanswered:
                raise GenerationError("An incomplete follow-up requires a search query.")
            return _resolve_answer(probe, previous, "reused"), previous
        if not probe.search_query.strip() or probe.parts or probe.unanswered:
            raise GenerationError("Expected a standalone search query.")
        query = probe.search_query
        if probe.prior_source_ids:
            ids = list(dict.fromkeys(probe.prior_source_ids))
            recent = {p["source"]["chunk_id"]: p for p in previous}
            if len(ids) > 10 or any(i not in recent and i not in cited_passages for i in ids):
                raise GenerationError("Unknown or excessive earlier citations.")
            selected = [recent[i] if i in recent else cited_passages[i] for i in ids]
            if any(i not in recent for i in ids):
                previous = _context(selected + previous)
                recalled = _resolve_answer(generate(previous, allow_search=False), previous, "reused")
                if recalled["status"] == "complete":
                    return recalled, previous
                supporting = {
                    source["chunk_id"] for part in recalled["parts"] for source in part["citations"]
                }
                selected = [p for p in previous if p["source"]["chunk_id"] in supporting]

    fresh = search(query)
    # Reserve space for the best new result and the earlier evidence needed for compound questions.
    passages = _context(fresh[:1] + selected + fresh[1:] + previous)
    if passages:
        draft = generate(passages, allow_search=False)
    else:
        draft = Draft(parts=[], unanswered=[question], search_query=None)
    return _resolve_answer(draft, passages, "searched"), passages
