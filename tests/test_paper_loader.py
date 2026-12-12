import base64
from pathlib import Path

import fitz
import pytest
from langchain_core.documents import Document

import backend.paper_loader as paper_loader


class FakeElement:
    def __init__(self, category, text, metadata=None, element_id="element-1"):
        self.category = category
        self.text = text
        self.metadata = metadata or {}
        self.id = element_id


def _write_pdf(path: Path, text: str | None = None) -> Path:
    pdf = fitz.open()
    page = pdf.new_page()
    if text:
        for line_number, line in enumerate(text.splitlines()):
            page.insert_text((72, 72 + line_number * 18), line, fontsize=10)
    pdf.save(path)
    pdf.close()
    return path


def test_text_layer_check_accepts_selectable_text_pdf(tmp_path):
    path = _write_pdf(
        tmp_path / "digital.pdf",
        "\n".join(
            [
                "This is a digital research paper with an extractable text layer.",
                "The document includes a methods section and experimental results.",
                "The paragraph provides enough selectable characters for processing.",
                "This final line ensures the example passes the minimum threshold.",
            ]
        ),
    )

    stats = paper_loader._validate_pdf_text_layer(path)

    assert stats["page_count"] == 1
    assert stats["extractable_characters"] >= paper_loader.MIN_PDF_TEXT_CHARS


def test_scanned_or_image_only_pdf_is_rejected_before_unstructured(tmp_path, monkeypatch):
    path = _write_pdf(tmp_path / "image-only.pdf")

    def unexpected_unstructured_import():
        raise AssertionError("Unstructured should not be imported for a rejected PDF.")

    monkeypatch.setattr(
        paper_loader,
        "_load_unstructured_functions",
        unexpected_unstructured_import,
    )

    with pytest.raises(paper_loader.ScannedPDFError, match="scanned or contains too little"):
        paper_loader.load_pdf(str(path))


def test_html_table_conversion_preserves_headers_and_cells():
    html = """
    <table>
      <thead><tr><th>Model</th><th>Accuracy</th></tr></thead>
      <tbody><tr><td>BERT</td><td>91%</td></tr></tbody>
    </table>
    """

    markdown = paper_loader._html_table_to_markdown(html)

    assert "| Model | Accuracy |" in markdown
    assert "| BERT | 91% |" in markdown


def test_html_table_conversion_escapes_cell_delimiters():
    html = "<table><tr><th>Metric</th></tr><tr><td>Precision | Recall</td></tr></table>"

    markdown = paper_loader._html_table_to_markdown(html)

    assert r"Precision \| Recall" in markdown


def test_table_elements_become_markdown_documents(monkeypatch):
    captured = {}

    def fake_chunk_by_title(elements, **kwargs):
        captured.update(kwargs)
        return elements

    monkeypatch.setattr(
        paper_loader,
        "_load_unstructured_functions",
        lambda: (None, None, None, fake_chunk_by_title),
    )
    table = FakeElement(
        "Table",
        "Model Accuracy\nBERT 91%",
        {
            "page_number": 4,
            "text_as_html": (
                "<table><tr><th>Model</th><th>Accuracy</th></tr>"
                "<tr><td>BERT</td><td>91%</td></tr></table>"
            ),
        },
        "table-4",
    )

    documents = paper_loader._elements_to_documents(
        [table],
        title="Research Paper",
        source="research-paper.pdf",
    )

    assert len(documents) == 1
    assert documents[0].metadata["element_type"] == "Table"
    assert documents[0].metadata["page_number"] == 4
    assert "| Model | Accuracy |" in documents[0].page_content
    assert captured["max_characters"] == paper_loader.CHUNK_SIZE
    assert captured["new_after_n_chars"] == paper_loader.CHUNK_PREFERRED_SIZE
    assert captured["isolate_table"] is True
    assert captured["repeat_table_headers"] is True


def test_table_chunk_does_not_expand_back_to_the_full_original_table(monkeypatch):
    original_table = FakeElement(
        "Table",
        "Full table rows",
        {
            "text_as_html": (
                "<table><tr><th>Metric</th></tr>"
                "<tr><td>row one</td></tr><tr><td>row two</td></tr></table>"
            )
        },
        "table-original",
    )
    table_chunk = FakeElement(
        "TableChunk",
        "Metric: row one",
        {"orig_elements": [original_table]},
        "table-chunk-1",
    )

    monkeypatch.setattr(
        paper_loader,
        "_load_unstructured_functions",
        lambda: (None, None, None, lambda elements, **kwargs: elements),
    )

    documents = paper_loader._elements_to_documents(
        [table_chunk],
        title="Research Paper",
        source="research-paper.pdf",
    )

    assert len(documents) == 1
    assert documents[0].page_content == "Metric: row one"


def test_extracted_visuals_are_saved_with_their_real_mime_extension(tmp_path):
    encoded_image = base64.b64encode(b"fake-png-payload").decode("ascii")
    image = FakeElement(
        "Image",
        "",
        {
            "page_number": 2,
            "image_base64": encoded_image,
            "image_mime_type": "image/png",
        },
        "figure-2",
    )

    asset_paths = paper_loader._save_embedded_visuals([image], tmp_path)

    assert "figure-2" in asset_paths
    saved_path = Path(asset_paths["figure-2"])
    assert saved_path.suffix == ".png"
    assert (tmp_path / saved_path.name).read_bytes() == b"fake-png-payload"
    assert "image_base64" not in image.metadata


def test_asset_directory_is_safe_and_deterministic():
    first = paper_loader.build_asset_dir("../../unsafe/session", "../../papers/demo.pdf")
    second = paper_loader.build_asset_dir("../../unsafe/session", "../../papers/demo.pdf")

    assert first == second
    assert ".." not in first.parts
    assert first.parts[0] == "document_assets"


def test_pdf_parser_calls_hi_res_with_table_and_image_extraction(tmp_path, monkeypatch):
    path = _write_pdf(
        tmp_path / "digital.pdf",
        "\n".join(
            [
                "This is a digital research paper with an extractable text layer.",
                "The document includes a methods section and experimental results.",
                "The paragraph provides enough selectable characters for processing.",
            ]
        ),
    )
    calls = {}

    def fake_partition_pdf(**kwargs):
        calls.update(kwargs)
        return [FakeElement("NarrativeText", "Extracted research text.")]

    monkeypatch.setattr(
        paper_loader,
        "_load_unstructured_functions",
        lambda: (fake_partition_pdf, None, None, lambda elements, **kwargs: elements),
    )
    monkeypatch.setattr(
        paper_loader,
        "_elements_to_documents",
        lambda elements, **kwargs: [Document(page_content="Extracted research text.", metadata={})],
    )

    documents = paper_loader.load_pdf(str(path), title="Digital Paper")

    assert len(documents) == 1
    assert calls["strategy"] == "hi_res"
    assert calls["infer_table_structure"] is True
    assert calls["extract_image_block_types"] == ["Image", "Table"]
    assert calls["extract_image_block_to_payload"] is True


def test_markdown_loader_uses_unstructured_partition_and_title_chunking(tmp_path, monkeypatch):
    markdown_path = tmp_path / "paper.md"
    markdown_path.write_text("# Introduction\nText about the paper.", encoding="utf-8")
    calls = {}

    title = FakeElement("Title", "Introduction", {"page_number": 1}, "title-1")
    paragraph = FakeElement("NarrativeText", "Text about the paper.", {"page_number": 1}, "text-1")

    def fake_partition_md(**kwargs):
        calls["partition"] = kwargs
        return [title, paragraph]

    def fake_chunk_by_title(elements, **kwargs):
        calls["chunking"] = kwargs
        return [
            FakeElement(
                "CompositeElement",
                "Introduction\nText about the paper.",
                {"page_number": 1, "orig_elements": elements},
                "chunk-1",
            )
        ]

    monkeypatch.setattr(
        paper_loader,
        "_load_unstructured_functions",
        lambda: (None, fake_partition_md, None, fake_chunk_by_title),
    )

    documents = paper_loader.load_markdown(
        str(markdown_path),
        title="Research Paper",
    )

    assert len(documents) == 1
    assert calls["partition"]["filename"] == str(markdown_path)
    assert documents[0].metadata["title"] == "Research Paper"
    assert documents[0].metadata["source"] == "paper.md"
    assert documents[0].metadata["section_title"] == "Introduction"
