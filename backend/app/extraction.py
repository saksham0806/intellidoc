from functools import lru_cache
from pathlib import Path


class DocumentError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@lru_cache(maxsize=1)
def _converter():
    from docling.datamodel.accelerator_options import (
        AcceleratorDevice,
        AcceleratorOptions,
    )
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        do_ocr=False, accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU)
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )


@lru_cache(maxsize=1)
def _chunker():
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import (
        HuggingFaceTokenizer,
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    content_limit = 256 - tokenizer.num_special_tokens_to_add(pair=False)
    return HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=content_limit),
        always_emit_headings=True,
    )


def extract_chunks(path: Path) -> list[tuple[str, list[int]]]:
    from docling.exceptions import ConversionError

    try:
        result = _converter().convert(path, raises_on_error=False)
    except ConversionError as exc:
        raise DocumentError(
            "invalid_pdf", "The PDF could not be read. Upload a valid replacement."
        ) from exc

    if not result.input.valid:
        raise DocumentError(
            "invalid_pdf", "The PDF could not be read. Upload a valid replacement."
        )
    if result.status != "success":
        raise RuntimeError("PDF conversion did not complete successfully")

    chunker = _chunker()
    chunks = []
    for chunk in chunker.chunk(dl_doc=result.document):
        text = chunker.contextualize(chunk)
        if not text.strip():
            continue
        if any(not item.prov for item in chunk.meta.doc_items):
            raise RuntimeError("PDF text is missing page provenance")
        pages = sorted(
            {provenance.page_no for item in chunk.meta.doc_items for provenance in item.prov}
        )
        if not pages or pages[0] < 1:
            raise RuntimeError("PDF text is missing page provenance")
        chunks.append((text, pages))

    if not chunks:
        raise DocumentError(
            "no_searchable_text",
            "No searchable text was found. Upload a searchable replacement PDF.",
        )
    return chunks
