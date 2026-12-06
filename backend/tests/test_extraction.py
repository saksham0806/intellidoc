from types import SimpleNamespace

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from app import extraction


@pytest.fixture
def real_chunker(monkeypatch):
    vocab = {token: index for index, token in enumerate(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "heading", "word"]
    )}
    backend = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    return extraction._chunker.__wrapped__()


def provenance(page, length):
    return ProvenanceItem(
        page_no=page,
        bbox=BoundingBox(l=0, t=0, r=100, b=100),
        charspan=(0, length),
    )


def test_real_chunker_splits_with_headings_and_source_pages(monkeypatch, tmp_path, real_chunker):
    document = DoclingDocument(name="long")
    document.add_page(page_no=1, size=Size(width=100, height=100))
    document.add_page(page_no=2, size=Size(width=100, height=100))
    document.add_heading(text="heading", prov=provenance(1, len("heading")))
    first_page = " ".join(["word"] * 600)
    second_page = " ".join(["word"] * 20)
    document.add_text(label=DocItemLabel.TEXT, text=first_page, prov=provenance(1, len(first_page)))
    document.add_text(label=DocItemLabel.TEXT, text=second_page, prov=provenance(2, len(second_page)))
    converter = SimpleNamespace(
        convert=lambda *args, **kwargs: SimpleNamespace(
            status="success", input=SimpleNamespace(valid=True), document=document
        )
    )
    monkeypatch.setattr(extraction, "_converter", lambda: converter)
    monkeypatch.setattr(extraction, "_chunker", lambda: real_chunker)

    chunks = extraction.extract_chunks(tmp_path / "long.pdf")

    assert len(chunks) > 2
    assert {page for _, pages in chunks for page in pages} == {1, 2}
    assert all("heading" in text for text, _ in chunks)
    assert all(
        len(real_chunker.tokenizer.tokenizer.encode(text, add_special_tokens=True)) <= 256
        for text, _ in chunks
    )


def test_real_chunker_rejects_image_only_document(monkeypatch, tmp_path, real_chunker):
    document = DoclingDocument(name="scan")
    document.add_page(page_no=1, size=Size(width=100, height=100))
    document.add_picture(prov=provenance(1, 0))
    converter = SimpleNamespace(
        convert=lambda *args, **kwargs: SimpleNamespace(
            status="success", input=SimpleNamespace(valid=True), document=document
        )
    )
    monkeypatch.setattr(extraction, "_converter", lambda: converter)
    monkeypatch.setattr(extraction, "_chunker", lambda: real_chunker)

    with pytest.raises(extraction.DocumentError, match="searchable") as error:
        extraction.extract_chunks(tmp_path / "scan.pdf")
    assert error.value.code == "no_searchable_text"


def test_real_chunker_keeps_heading_only_document(monkeypatch, tmp_path, real_chunker):
    document = DoclingDocument(name="heading")
    document.add_page(page_no=1, size=Size(width=100, height=100))
    document.add_heading(text="heading", prov=provenance(1, len("heading")))
    converter = SimpleNamespace(
        convert=lambda *args, **kwargs: SimpleNamespace(
            status="success", input=SimpleNamespace(valid=True), document=document
        )
    )
    monkeypatch.setattr(extraction, "_converter", lambda: converter)
    monkeypatch.setattr(extraction, "_chunker", lambda: real_chunker)

    chunks = extraction.extract_chunks(tmp_path / "heading.pdf")

    assert len(chunks) == 1
    assert chunks[0][0].strip() == "heading"
    assert chunks[0][1] == [1]


def test_extraction_preserves_context_and_all_source_pages(monkeypatch, tmp_path):
    items = [
        SimpleNamespace(prov=[SimpleNamespace(page_no=2)]),
        SimpleNamespace(prov=[SimpleNamespace(page_no=1), SimpleNamespace(page_no=2)]),
    ]
    chunk = SimpleNamespace(text="body", meta=SimpleNamespace(doc_items=items))
    converter = SimpleNamespace(
        convert=lambda *args, **kwargs: SimpleNamespace(
            status="success", input=SimpleNamespace(valid=True), document=object()
        )
    )
    chunker = SimpleNamespace(
        chunk=lambda **kwargs: iter([chunk]),
        contextualize=lambda chunk: "Heading\n" + chunk.text,
    )
    monkeypatch.setattr(extraction, "_converter", lambda: converter)
    monkeypatch.setattr(extraction, "_chunker", lambda: chunker)

    assert extraction.extract_chunks(tmp_path / "file.pdf") == [
        ("Heading\nbody", [1, 2])
    ]


def test_empty_pdf_requests_searchable_replacement(monkeypatch, tmp_path):
    converter = SimpleNamespace(
        convert=lambda *args, **kwargs: SimpleNamespace(
            status="success", input=SimpleNamespace(valid=True), document=object()
        )
    )
    chunker = SimpleNamespace(chunk=lambda **kwargs: iter([]))
    monkeypatch.setattr(extraction, "_converter", lambda: converter)
    monkeypatch.setattr(extraction, "_chunker", lambda: chunker)

    with pytest.raises(extraction.DocumentError, match="searchable") as error:
        extraction.extract_chunks(tmp_path / "scan.pdf")
    assert error.value.code == "no_searchable_text"


def test_invalid_pdf_requests_replacement(monkeypatch, tmp_path):
    converter = SimpleNamespace(
        convert=lambda *args, **kwargs: SimpleNamespace(
            status="failure", input=SimpleNamespace(valid=False)
        )
    )
    monkeypatch.setattr(extraction, "_converter", lambda: converter)

    with pytest.raises(extraction.DocumentError) as error:
        extraction.extract_chunks(tmp_path / "corrupt.pdf")
    assert error.value.code == "invalid_pdf"


def test_incomplete_conversion_does_not_report_bad_pdf(monkeypatch, tmp_path):
    converter = SimpleNamespace(
        convert=lambda *args, **kwargs: SimpleNamespace(
            status="partial_success", input=SimpleNamespace(valid=True)
        )
    )
    monkeypatch.setattr(extraction, "_converter", lambda: converter)

    with pytest.raises(RuntimeError, match="conversion"):
        extraction.extract_chunks(tmp_path / "file.pdf")


def test_unattributed_chunk_is_not_accepted(monkeypatch, tmp_path):
    converter = SimpleNamespace(
        convert=lambda *args, **kwargs: SimpleNamespace(
            status="success", input=SimpleNamespace(valid=True), document=object()
        )
    )
    chunk = SimpleNamespace(text="body", meta=SimpleNamespace(doc_items=[]))
    chunker = SimpleNamespace(
        chunk=lambda **kwargs: iter([chunk]), contextualize=lambda chunk: chunk.text
    )
    monkeypatch.setattr(extraction, "_converter", lambda: converter)
    monkeypatch.setattr(extraction, "_chunker", lambda: chunker)

    with pytest.raises(RuntimeError, match="page"):
        extraction.extract_chunks(tmp_path / "file.pdf")
