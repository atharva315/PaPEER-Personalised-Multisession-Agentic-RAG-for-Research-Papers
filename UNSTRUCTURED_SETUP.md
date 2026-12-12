# Unstructured ingestion setup

PaPEER uses the open-source Unstructured library locally for PDF, Markdown, webpage, and ArXiv-PDF parsing. No Unstructured hosted API is used.

## Python dependencies

The main application dependencies remain in \`requirements.txt\` and \`uv.lock\`. The heavier PDF layout-inference stack is intentionally isolated in \`requirements-ingestion.txt\`.

### Windows PowerShell (Python 3.12)

From the repository root:

\`\`\`powershell
uv sync --locked
uv pip install --python .venv\Scripts\python.exe -r requirements-ingestion.txt
\`\`\`

The requirements file includes the Windows libmagic wheel. Install a Windows build of **Poppler** and **Tesseract OCR**, then add their executable directories to the system \`PATH\`. Open a new terminal after changing PATH.

Verify the tools:

\`\`\`powershell
pdftoppm -v
tesseract --version
uv run --no-sync python -c "import magic; print('libmagic import: OK')"
uv run --no-sync python -c "from unstructured.partition.pdf import partition_pdf; from unstructured.partition.md import partition_md; print('Unstructured partitioners: OK')"
\`\`\`

If the Windows libmagic import fails, check that \`python-magic-bin\` is installed in the project's \`.venv\` and that the environment is using 64-bit Python. The upstream Unstructured/Python-Magic installation notes describe platform-specific libmagic requirements.

Launch the app without allowing uv to remove the separately installed optional parser dependencies:

\`\`\`powershell
uv run --no-sync streamlit run app.py
\`\`\`

### Linux / Docker

Install the optional Python dependencies:

\`\`\`bash
uv sync --locked
uv pip install -r requirements-ingestion.txt
uv run --no-sync streamlit run app.py
\`\`\`

The Dockerfile installs the required system libraries (libmagic, Poppler, Tesseract, and shared image-inference libraries) and the optional ingestion requirements.

## Processing behaviour

- PDFs and ArXiv PDFs use Unstructured \`partition_pdf(strategy="hi_res")\`, table-structure inference, and image/table block extraction.
- PDFs are checked for a selectable text layer before Unstructured is invoked. Scanned/image-only PDFs are rejected; PaPEER does not run OCR as a fallback for those documents.
- Markdown uses \`partition_md\`.
- Web pages use \`partition_html\`; HTML tables are extracted separately because the HTML partitioner does not provide the same table element output as the PDF partitioner.
- Unstructured \`chunk_by_title\` preserves detected section boundaries and keeps tables isolated. It is structural section-aware chunking, not an LLM semantic-topic classifier.
- Extracted PDF image/table block files are persisted below \`document_assets/<session>/...\`. Qdrant payload metadata stores references to these files. The original uploaded PDF remains temporary and is deleted after ingestion.
- Gemini's existing text embedding model embeds text/table text/captions/context, not raw image pixels. This release does not add multimodal image embeddings or figure-description generation by a vision model.
- Ingestion success messages show parsing time separately from Gemini embedding + Qdrant indexing time. First-run PDF parsing can take longer while model weights are downloaded.

## Persistent storage

Do not commit \`document_assets/\`. For Docker, mount a persistent volume at \`/app/document_assets\`. The Dockerfile sets \`HF_HOME=/app/model_cache\` and exposes that directory as a volume so downloaded model weights can also be retained across container replacement.

## Privacy

PaPEER sets Unstructured's \`DO_NOT_TRACK=true\` by default. This disables Unstructured's optional package telemetry. No document content is sent to an Unstructured hosted service by this implementation.

## Troubleshooting

- If \`partition_pdf\` reports missing Poppler, check \`pdftoppm -v\` and PATH.
- If OCR-related binaries are missing, check \`tesseract --version\`.
- If \`libmagic\` cannot be loaded on Windows, verify \`python-magic-bin\` is installed in the same \`.venv\`.
- The first \`hi_res\` run can download local layout-model weights. Keep the model cache directory writable.
- If a PDF is rejected as scanned, it may contain no usable selectable text layer. Scanned/image-only PDFs are intentionally outside the current supported input scope.
