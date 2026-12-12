import base64
import hashlib
import logging
import math
import mimetypes
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import fitz
from bs4 import BeautifulSoup
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}(?:v\d+)?)")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
CHUNK_PREFERRED_SIZE = 800
MIN_PDF_TEXT_CHARS = 80
MIN_PDF_TEXT_CHARS_PER_PAGE = 20
PDF_STRATEGY = "hi_res"

logger = logging.getLogger(__name__)

# Disable Unstructured's optional package telemetry for local document processing.
os.environ.setdefault("DO_NOT_TRACK", "true")

_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    add_start_index=True,
)


class ScannedPDFError(ValueError):
    """Raised when a PDF has too little selectable text for the supported workflow."""


def build_asset_dir(session_id: str, source_key: str) -> Path:
    """Return a stable, traversal-safe directory for extracted document assets."""
    session_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", session_id).strip("_") or "session"
    source_label = Path(source_key).stem if source_key else "document"
    source_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", source_label).strip("-._")[:48]
    source_slug = source_slug or "document"
    digest = hashlib.sha256(source_key.encode("utf-8", errors="replace")).hexdigest()[:10]
    return Path("document_assets") / session_slug / f"{source_slug}-{digest}"


def _load_unstructured_functions():
    """Import optional Unstructured components only when an ingestion path needs them."""
    try:
        from unstructured.chunking.title import chunk_by_title
        from unstructured.partition.html import partition_html
        from unstructured.partition.md import partition_md
        from unstructured.partition.pdf import partition_pdf
    except ImportError as exc:
        raise RuntimeError(
            "The Unstructured ingestion dependencies are not installed. "
            "Run: uv pip install -r requirements-ingestion.txt"
        ) from exc

    return partition_pdf, partition_md, partition_html, chunk_by_title


def _metadata_value(element: Any, key: str, default: Any = None) -> Any:
    metadata = getattr(element, "metadata", None)
    if metadata is None:
        return default
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return getattr(metadata, key, default)


def _element_category(element: Any) -> str:
    return str(getattr(element, "category", "") or type(element).__name__)


def _element_text(element: Any) -> str:
    return str(getattr(element, "text", "") or "").strip()


def _validate_pdf_text_layer(file_path: str | Path) -> dict[str, int]:
    """Reject image-only or nearly empty PDFs before invoking layout inference."""
    try:
        with fitz.open(file_path) as pdf:
            page_count = len(pdf)
            page_char_counts = [
                sum(character.isalnum() for character in (page.get_text("text") or ""))
                for page in pdf
            ]
    except Exception as exc:
        raise ValueError(f"Could not open PDF: {exc}") from exc

    if page_count == 0:
        raise ValueError("The PDF contains no pages.")

    total_chars = sum(page_char_counts)
    pages_with_text = sum(count >= MIN_PDF_TEXT_CHARS_PER_PAGE for count in page_char_counts)
    minimum_total = max(MIN_PDF_TEXT_CHARS, page_count * MIN_PDF_TEXT_CHARS_PER_PAGE)
    minimum_text_pages = max(1, math.ceil(page_count * 0.20))

    if total_chars < minimum_total or pages_with_text < minimum_text_pages:
        raise ScannedPDFError(
            "This PDF appears to be scanned or contains too little selectable text. "
            "PaPEER currently accepts text-based PDFs only; scanned/image-only PDFs are not supported."
        )

    return {
        "page_count": page_count,
        "extractable_characters": total_chars,
        "pages_with_text": pages_with_text,
    }


def _html_table_to_markdown(table_html: str | None) -> str:
    """Convert an Unstructured HTML table representation into readable Markdown."""
    if not table_html:
        return ""

    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table") or soup
    rows: list[list[str]] = []

    for row in table.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)
        if not cells:
            cells = row.find_all(["th", "td"])
        values = [
            cell.get_text(" ", strip=True).replace("|", r"\|").replace("\n", " ")
            for cell in cells
        ]
        if values:
            rows.append(values)

    if not rows:
        return ""

    column_count = max(len(row) for row in rows)
    normalized_rows = [row + [""] * (column_count - len(row)) for row in rows]
    header = normalized_rows[0]
    separator = ["---"] * column_count

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in normalized_rows[1:])
    return "\n".join(lines)


def _relative_asset_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _save_embedded_visuals(
    elements: list[Any],
    asset_dir: Path | None,
) -> dict[str, str]:
    """Persist Unstructured's extracted Image/Table blocks and remove base64 from metadata."""
    asset_paths: dict[str, str] = {}

    for index, element in enumerate(elements):
        metadata = getattr(element, "metadata", None)
        encoded = _metadata_value(element, "image_base64")
        if not encoded:
            continue

        if asset_dir is None:
            asset_dir = Path("document_assets") / "unassigned" / "document"

        try:
            if isinstance(encoded, bytes):
                image_bytes = encoded
            else:
                encoded_text = str(encoded)
                if encoded_text.startswith("data:") and "," in encoded_text:
                    encoded_text = encoded_text.split(",", 1)[1]
                image_bytes = base64.b64decode(encoded_text, validate=True)

            asset_dir.mkdir(parents=True, exist_ok=True)
            page_number = _metadata_value(element, "page_number", 0) or 0
            element_id = str(getattr(element, "id", "") or index)
            safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", element_id)[:48] or str(index)
            mime_type = str(_metadata_value(element, "image_mime_type") or "image/jpeg")
            extension = mimetypes.guess_extension(mime_type.split(";", 1)[0]) or ".bin"
            if extension == ".jpe":
                extension = ".jpg"
            image_path = asset_dir / f"page-{int(page_number):03d}-element-{safe_id}{extension}"
            image_path.write_bytes(image_bytes)
            asset_paths[element_id] = _relative_asset_path(image_path)
        except (ValueError, OSError, TypeError) as exc:
            logger.warning("Could not persist extracted visual block %s: %s", index, exc)
        finally:
            if metadata is not None and not isinstance(metadata, dict):
                try:
                    metadata.image_base64 = None
                except (AttributeError, TypeError, ValueError):
                    pass
            elif isinstance(metadata, dict):
                metadata.pop("image_base64", None)

    return asset_paths


def _original_elements(chunk: Any) -> list[Any]:
    originals = _metadata_value(chunk, "orig_elements", [])
    return list(originals) if isinstance(originals, (list, tuple)) else []


def _page_numbers(elements: list[Any]) -> list[int]:
    numbers: set[int] = set()
    for element in elements:
        value = _metadata_value(element, "page_number")
        try:
            if value is not None:
                numbers.add(int(value))
        except (TypeError, ValueError):
            continue
    return sorted(numbers)


def _image_context(elements: list[Any], image_index: int) -> str:
    image = elements[image_index]
    image_page = _metadata_value(image, "page_number")
    candidates: list[tuple[int, int, str]] = []

    for index in range(max(0, image_index - 3), min(len(elements), image_index + 4)):
        if index == image_index:
            continue
        element = elements[index]
        page = _metadata_value(element, "page_number")
        if image_page is not None and page is not None and page != image_page:
            continue

        category = _element_category(element)
        content = _element_text(element)
        if not content:
            continue

        if category in {"FigureCaption", "Caption"}:
            priority = 0
        elif category in {"NarrativeText", "Text", "Title"}:
            priority = 1
        else:
            continue

        candidates.append((priority, abs(index - image_index), content))

    candidates.sort(key=lambda item: (item[0], item[1]))
    return " ".join(item[2] for item in candidates[:2])


def _elements_to_documents(
    elements: list[Any],
    *,
    title: str,
    source: str,
    asset_dir: Path | None = None,
) -> list[Document]:
    """Apply section-aware chunking and convert safe metadata into LangChain Documents."""
    if not elements:
        return []

    _, _, _, chunk_by_title = _load_unstructured_functions()
    asset_paths = _save_embedded_visuals(elements, asset_dir)

    chunk_started = time.perf_counter()
    chunks = chunk_by_title(
        elements,
        max_characters=CHUNK_SIZE,
        new_after_n_chars=CHUNK_PREFERRED_SIZE,
        overlap=CHUNK_OVERLAP,
        overlap_all=False,
        combine_text_under_n_chars=200,
        multipage_sections=True,
        include_orig_elements=True,
        repeat_table_headers=True,
        isolate_table=True,
    )
    chunk_seconds = time.perf_counter() - chunk_started

    documents: list[Document] = []
    for chunk_index, chunk in enumerate(chunks):
        category = _element_category(chunk)
        originals = _original_elements(chunk) or [chunk]
        original_categories = sorted({_element_category(element) for element in originals})
        page_numbers = _page_numbers(originals)

        table_html = _metadata_value(chunk, "text_as_html")
        if category == "Table" and not table_html:
            for original in originals:
                table_html = _metadata_value(original, "text_as_html")
                if table_html:
                    break

        page_content = _element_text(chunk)
        if category in {"Table", "TableChunk"}:
            page_content = _html_table_to_markdown(table_html) or page_content

        if not page_content:
            continue

        section_titles = [
            _element_text(element)
            for element in originals
            if _element_category(element) == "Title" and _element_text(element)
        ]

        referenced_assets = sorted(
            {
                asset_paths[str(getattr(element, "id", ""))]
                for element in originals
                if str(getattr(element, "id", "")) in asset_paths
            }
        )

        metadata: dict[str, Any] = {
            "title": title,
            "source": source,
            "element_type": category,
            "element_types": original_categories,
            "chunk_index": chunk_index,
            "page_numbers": page_numbers,
        }
        if page_numbers:
            metadata["page_number"] = page_numbers[0]
        if section_titles:
            metadata["section_title"] = section_titles[-1]
        if referenced_assets:
            metadata["asset_paths"] = referenced_assets
        if category in {"Table", "TableChunk"} and table_html:
            metadata["table_html"] = str(table_html)

        documents.append(Document(page_content=page_content, metadata=metadata))

    # An image element can contain no searchable text. Add a searchable record only
    # when a caption or nearby page text provides meaningful context for that image.
    for image_index, element in enumerate(elements):
        element_id = str(getattr(element, "id", "") or "")
        asset_path = asset_paths.get(element_id)
        if not asset_path or _element_category(element) != "Image":
            continue
        if _element_text(element):
            continue

        context = _image_context(elements, image_index)
        page_number = _metadata_value(element, "page_number")
        context_text = context or "No caption or nearby descriptive text was extracted."
        image_description = (
            f"Figure/image from {title}. "
            f"Page: {page_number if page_number is not None else 'unknown'}. "
            f"Caption and nearby context: {context_text}"
        )
        documents.append(
            Document(
                page_content=image_description,
                metadata={
                    "title": title,
                    "source": source,
                    "element_type": "Image",
                    "page_number": page_number,
                    "asset_paths": [asset_path],
                },
            )
        )

    logger.info(
        "Unstructured chunking completed: source=%s chunks=%d images_saved=%d duration_seconds=%.2f",
        source,
        len(documents),
        len(asset_paths),
        chunk_seconds,
    )
    return documents


def load_pdf(
    file_path: str,
    *,
    title: str | None = None,
    source: str | None = None,
    asset_dir: Path | None = None,
) -> list[Document]:
    """Parse a text-based PDF locally with Unstructured hi_res and section-aware chunking."""
    source_title = title or Path(file_path).stem
    source_name = source or Path(file_path).name
    pdf_stats = _validate_pdf_text_layer(file_path)

    partition_pdf, _, _, _ = _load_unstructured_functions()
    started = time.perf_counter()
    elements = partition_pdf(
        filename=file_path,
        strategy=PDF_STRATEGY,
        infer_table_structure=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_to_payload=True,
        include_page_breaks=True,
    )
    partition_seconds = time.perf_counter() - started

    if not elements:
        raise ValueError(f"No extractable document elements were found in {source_title}.")

    docs = _elements_to_documents(
        elements,
        title=source_title,
        source=source_name,
        asset_dir=asset_dir,
    )
    if not docs:
        raise ValueError(f"No searchable text or table content was extracted from {source_title}.")

    logger.info(
        "PDF ingestion completed: title=%s pages=%d extractable_chars=%d elements=%d chunks=%d "
        "partition_seconds=%.2f total_parser_seconds=%.2f strategy=%s",
        source_title,
        pdf_stats["page_count"],
        pdf_stats["extractable_characters"],
        len(elements),
        len(docs),
        partition_seconds,
        time.perf_counter() - started,
        PDF_STRATEGY,
    )
    return docs


def load_text(file_path: str) -> list[Document]:
    docs = TextLoader(file_path, encoding="utf-8").load()
    title = Path(file_path).stem
    for doc in docs:
        doc.metadata.update({"title": title, "source": Path(file_path).name})
    return _text_splitter.split_documents(docs)


def load_markdown(
    file_path: str,
    *,
    title: str | None = None,
    asset_dir: Path | None = None,
) -> list[Document]:
    _, partition_md, _, _ = _load_unstructured_functions()
    source_title = title or Path(file_path).stem
    started = time.perf_counter()
    elements = partition_md(filename=file_path)
    docs = _elements_to_documents(
        elements,
        title=source_title,
        source=Path(file_path).name,
        asset_dir=asset_dir,
    )
    logger.info(
        "Markdown ingestion completed: title=%s elements=%d chunks=%d duration_seconds=%.2f",
        source_title,
        len(elements),
        len(docs),
        time.perf_counter() - started,
    )
    if not docs:
        raise ValueError(f"No searchable content was extracted from {source_title}.")
    return docs


def load_webpage(url: str, *, asset_dir: Path | None = None) -> list[Document]:
    parsed_url = urllib.parse.urlparse(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("Only valid HTTP or HTTPS webpage URLs are supported.")

    _, _, partition_html, _ = _load_unstructured_functions()
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PaPEER/1.0 (+document ingestion)"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        html = response.read().decode(charset, errors="replace")

    soup = BeautifulSoup(html, "html.parser")
    title_element = soup.find("title")
    title = title_element.get_text(" ", strip=True) if title_element else url
    if not title:
        title = url

    # HTML partitioning does not emit dedicated Table elements. Extract tables
    # separately and remove them from the HTML passed to the normal partitioner.
    table_documents: list[Document] = []
    for table_index, table in enumerate(soup.find_all("table")):
        table_html = str(table)
        table_markdown = _html_table_to_markdown(table_html)
        if table_markdown:
            caption_element = table.find("caption")
            caption = caption_element.get_text(" ", strip=True) if caption_element else ""
            content = f"Table from {title}."
            if caption:
                content += f" Caption: {caption}."
            content += f"\n\n{table_markdown}"
            table_documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "title": title,
                        "source": url,
                        "element_type": "Table",
                        "table_index": table_index,
                        "table_html": table_html,
                    },
                )
            )
        table.decompose()

    # Keep image references and useful alt/caption text without downloading arbitrary assets.
    image_documents: list[Document] = []
    for image_index, image in enumerate(soup.find_all("img")):
        image_url = urllib.parse.urljoin(url, str(image.get("src") or ""))
        alt_text = str(image.get("alt") or image.get("title") or "").strip()
        figure = image.find_parent("figure")
        caption_element = figure.find("figcaption") if figure else None
        caption = caption_element.get_text(" ", strip=True) if caption_element else ""
        description = " ".join(part for part in [alt_text, caption] if part)
        if description:
            image_documents.append(
                Document(
                    page_content=f"Image/figure from {title}: {description}",
                    metadata={
                        "title": title,
                        "source": url,
                        "element_type": "Image",
                        "image_url": image_url,
                        "image_index": image_index,
                    },
                )
            )

    started = time.perf_counter()
    elements = partition_html(text=str(soup))
    docs = _elements_to_documents(
        elements,
        title=title,
        source=url,
        asset_dir=asset_dir,
    )
    docs.extend(table_documents)
    docs.extend(image_documents)

    logger.info(
        "Web ingestion completed: url=%s elements=%d chunks=%d tables=%d image_refs=%d duration_seconds=%.2f",
        url,
        len(elements),
        len(docs),
        len(table_documents),
        len(image_documents),
        time.perf_counter() - started,
    )
    if not docs:
        raise ValueError(f"No searchable content was extracted from {url}.")
    return docs


def _extract_arxiv_id(query: str) -> str | None:
    """Return bare ArXiv ID (without version suffix) when present in the query."""
    match = _ARXIV_ID_RE.search(query)
    if match:
        return re.sub(r"v\d+$", "", match.group(1))
    return None


def _arxiv_api_lookup(arxiv_id: str) -> str:
    """Fetch a paper title by ID from the ArXiv Atom API."""
    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    with urllib.request.urlopen(url, timeout=10) as response:
        xml = response.read().decode("utf-8", errors="replace")
    titles = re.findall(r"<title>(.*?)</title>", xml, re.DOTALL)
    return re.sub(r"\s+", " ", titles[1]).strip() if len(titles) > 1 else arxiv_id


def _arxiv_search(query: str) -> str:
    """Search ArXiv by title phrase and return the top result's bare paper ID."""
    phrase = query.strip('"')
    search_query = urllib.parse.quote(f'ti:"{phrase}"')
    url = (
        "https://export.arxiv.org/api/query?"
        f"search_query={search_query}&max_results=1&sortBy=relevance"
    )
    with urllib.request.urlopen(url, timeout=15) as response:
        xml = response.read().decode("utf-8", errors="replace")
    match = re.search(
        r"<id>https?://arxiv\.org/abs/(\d{4}\.\d{4,5}(?:v\d+)?)</id>",
        xml,
    )
    if not match:
        raise ValueError(f"No ArXiv paper found for: {query}")
    return re.sub(r"v\d+$", "", match.group(1))


def _load_arxiv_by_id(arxiv_id: str, asset_dir: Path | None = None) -> list[Document]:
    """Download an ArXiv PDF to a temporary file and parse it through the same PDF pipeline."""
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
    request = urllib.request.Request(
        pdf_url,
        headers={"User-Agent": "PaPEER/1.0 (+document ingestion)"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        pdf_bytes = response.read()

    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temporary_file:
            temporary_file.write(pdf_bytes)
            temporary_path = temporary_file.name

        title = ""
        try:
            title = _arxiv_api_lookup(arxiv_id)
        except Exception:
            logger.warning("Could not retrieve ArXiv title for %s; using its ID.", arxiv_id)

        return load_pdf(
            temporary_path,
            title=title or f"arXiv-{arxiv_id}",
            source=f"https://arxiv.org/abs/{arxiv_id}",
            asset_dir=asset_dir,
        )
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


def load_arxiv(query: str, *, asset_dir: Path | None = None) -> list[Document]:
    arxiv_id = _extract_arxiv_id(query) or _arxiv_search(query)
    return _load_arxiv_by_id(arxiv_id, asset_dir=asset_dir)


def load_document(
    source: str,
    *,
    title: str | None = None,
    source_name: str | None = None,
    asset_dir: Path | None = None,
) -> list[Document]:
    """Dispatch local files to the appropriate format-specific parser."""
    extension = Path(source).suffix.lower()
    source_title = title or Path(source).stem

    if extension == ".pdf":
        return load_pdf(
            source,
            title=source_title,
            source=source_name or Path(source).name,
            asset_dir=asset_dir,
        )
    if extension == ".txt":
        docs = load_text(source)
        for document in docs:
            document.metadata["title"] = source_title
            if source_name:
                document.metadata["source"] = source_name
        return docs
    if extension in {".md", ".markdown"}:
        docs = load_markdown(source, title=source_title, asset_dir=asset_dir)
        if source_name:
            for document in docs:
                document.metadata["source"] = source_name
        return docs

    raise ValueError(f"Unsupported file type: {extension}")
