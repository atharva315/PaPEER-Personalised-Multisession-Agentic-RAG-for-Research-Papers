# PaPEER — Research Paper Assistant

A personal, multi-session research assistant that lets you upload academic papers, ask questions about them, verify claims against recent literature, and use web search through a conversational interface.

PaPEER is built with **Streamlit, LangGraph, LangChain, Gemini, Qdrant Cloud, Tavily, and SQLite**.

> **Project status:** The Gemini integration and current chat/graph-state fixes are implemented and have been tested locally by the project owner. Further RAG-quality improvements and deployment validation (Docker, AWS, and/or Streamlit Community Cloud) are the next development phases. This README describes the currently implemented baseline, not planned features.

---

## Features currently implemented

| Feature | Current behaviour |
|---|---|
| Paper Q&A | Ask questions about documents uploaded to the active chat. Retrieved passages are supplied to Gemini for answer generation. |
| Agentic retrieval | A LangGraph retrieval agent chooses between the session's Qdrant collection and Tavily web search. It can make sequential tool calls, with a bounded attempt limit. |
| Claim verification | Checks a claim against recent literature using separate general-web and ArXiv-targeted Tavily searches, then generates a verdict and paper links. |
| Direct answers | Stable general-knowledge questions are answered using Gemini without a Qdrant or Tavily retrieval step. |
| Multi-session chats | Each chat has a unique session/thread ID, its own LangGraph checkpoint thread, and its own Qdrant collection. |
| Chat naming and restoration | The first user question is used to generate a session title. Session metadata is stored in `sessions.json`; LangGraph conversation state is stored in SQLite. |
| Document ingestion | Uses Unstructured locally for text-based PDFs, Markdown, webpages, and ArXiv PDFs; TXT retains the existing text loader. Scanned/image-only PDFs are rejected. |
| Latest Graph State | One expandable inspector shows the latest LangGraph state for the active chat, including message/tool-call details. |
| `/btw` side channel | Answers off-topic questions outside the paper-chat workflow. It uses Gemini and may use Tavily for current information; these exchanges are not stored in the active chat history. |
| Embedding cache | Cached document and query embeddings reduce repeated embedding API calls. |
| Structured extraction | Unstructured extracts PDF layout, tables, image blocks, and section-aware chunks; Markdown and HTML use format-specific partitioners. |

The application is intended for **personal use** at this stage. It does not implement user authentication or per-user authorization and should not be treated as a secure multi-user service.

---

## Application workflow

### Main chat flow

When a user submits a question, Streamlit sends it to the LangGraph workflow using the active chat's `thread_id`.

```text
User question
     |
     v
Router (Gemini structured output)
     |
     +---- direct_answer ------------------------------+
     |                                                 |
     +---- verify_claim --> Tavily web + ArXiv search  |
     |                                                 |
     +---- retrieve --> Retrieval agent                |
                         |                             |
                         +--> Qdrant tool (chat papers) |
                         |                             |
                         +--> Tavily tool (web search)  |
                         |                             |
                         +--> Relevance check           |
                                  |                     |
                                  +--> Query rewrite ---+
                                  |    (at most once)   |
                                  v
                           Generate final answer
                                  |
                                  v
                      Store checkpoint and display
                      one completed answer in Streamlit
```

### Routing decisions

The router returns exactly one of three routes, defined by `RouterDecision` in `backend/models.py`:

- **`retrieve`** — questions about uploaded papers and questions needing current information. The retrieval agent then selects the appropriate tool: Qdrant for uploaded-paper content or Tavily for current web information.
- **`verify_claim`** — requests to check whether a paper claim remains valid or has been superseded. This path performs a general web search and an ArXiv-targeted search.
- **`direct_answer`** — stable general-knowledge questions that do not need external retrieval.

The router itself does **not** choose between Qdrant and Tavily. That choice belongs to the retrieval agent after the router selects `retrieve`.

### Retrieval agent and tool execution

- The retrieval agent is instructed to gather context only; it must not write the final user-facing answer.
- The agent has two tools: `retrieve_from_vectorstore` and `web_search`.
- One tool call is retained and executed per agent response. If the model returns multiple tool calls, the graph keeps one before passing the message to LangGraph's `ToolNode`.
- Tool calls are executed sequentially across agent/tool cycles, not concurrently for the same response.
- The graph permits up to **three sequential tool calls per retrieval cycle**.
- Retrieved chunks are deduplicated before relevance evaluation.
- The current relevance check evaluates the first three retrieved chunks together. If the context is not relevant, the graph may rewrite the query once and retry retrieval.
- `generate_answer_node()` is the only node that produces the final answer for the main chat flow.

The number of chunks retrieved is selected by the agent through the retriever tool schema (default `k=4`, maximum `k=10`).

### Response rendering and graph inspection

The main chat currently calls `graph.invoke()`, reads the final `answer` field once, and renders it once. The main answer is therefore displayed after graph execution completes; **token-by-token streaming is not currently implemented for the main chat**.

The `Latest Graph State` expander displays the active chat's latest checkpoint snapshot. It includes message types, message content previews, tool-call names/arguments where present, retrieved document previews, and the other state fields. LangGraph may retain multiple internal checkpoints during a turn; the UI intentionally shows one latest snapshot rather than a separate panel for every internal message.

The `/btw` side channel is separate and streams its generated response. It does not read or write the chat's Qdrant collection or LangGraph checkpoint history.

---

## Document ingestion and structured extraction

The ingestion layer uses the open-source Unstructured library locally. It does not call the paid Unstructured Transform API.

| Source | Parser and processing |
|---|---|
| PDF | Unstructured `partition_pdf(strategy="hi_res")`, table-structure inference, and image/table block extraction |
| Markdown | Unstructured `partition_md` |
| Webpage | Unstructured `partition_html`, with HTML tables extracted separately and converted to Markdown |
| ArXiv | Existing ID/title lookup and PDF download, followed by the same PDF parser |
| TXT | Existing LangChain `TextLoader` and recursive splitter |

### PDF handling

- Before parsing, PaPEER checks that a selectable text layer exists. Scanned/image-only PDFs or PDFs with too little extractable text are rejected. OCR is not used as a fallback for those inputs.
- PDFs use the local `hi_res` strategy so layout detection and table-structure inference can run. This is more computationally expensive than text-only extraction.
- The extracted elements are converted into LangChain `Document` objects.
- Tables are kept as isolated table elements; structured HTML is converted to Markdown for text embeddings. Oversized table chunks retain their own extracted chunk text.
- Section-aware `by_title` chunking uses a hard maximum of 1,000 characters, a preferred new-chunk threshold of 800 characters, and 200-character overlap. This respects detected headings; it is not an LLM-based semantic topic classifier.
- Image/table block files are saved under `document_assets/<session>/...`. Qdrant metadata stores references to those files. The original uploaded PDF is still a temporary file and is deleted after ingestion.

### Image and table limitations

Gemini's existing `gemini-embedding-001` adapter embeds text, not raw image pixels. PDF figure records use captions and nearby extracted text where available, and extracted PDF image files are retained separately. Webpage images are represented by their source URL, alt text, and figure caption; image bytes are not downloaded. This change does not implement multimodal image embeddings, vision-language figure descriptions, or image-based semantic search. Those can be evaluated as a later enhancement.

### Installing the optional parser stack

The core project dependency set and `uv.lock` remain unchanged. Install the additional document-ingestion dependencies separately:

**Windows PowerShell (Python 3.12):**

```powershell
uv sync --locked
uv pip install --python .venv\Scripts\python.exe -r requirements-ingestion.txt
uv run --no-sync streamlit run app.py
```

Install Windows builds of Poppler and Tesseract and add their executable directories to PATH. The optional requirements include the Windows libmagic wheel. Run `pdftoppm -v`, `tesseract --version`, and `uv run --no-sync python -c "import magic; print('libmagic OK')"` to verify system dependencies.

**Linux/macOS:**

```bash
uv sync --locked
uv pip install -r requirements-ingestion.txt
uv run --no-sync streamlit run app.py
```

For Linux/Docker, install `libmagic1`, `poppler-utils`, `tesseract-ocr`, `libgl1`, `libglib2.0-0`, and `libgomp1`. The Dockerfile installs these automatically.

See [UNSTRUCTURED_SETUP.md](UNSTRUCTURED_SETUP.md) for details. First-time `hi_res` processing may download layout-model weights; Docker configures a persistent model-cache volume. Extracted images are written to `document_assets/`, which must also be persisted and is ignored by Git.

Unstructured's optional package telemetry is disabled by PaPEER with `DO_NOT_TRACK=true`.

### Ingestion latency

The Streamlit success message reports parsing duration separately from Gemini embedding + Qdrant indexing duration, plus total time for uploaded files. These timings are runtime measurements from the machine and API configuration executing the ingestion; no fixed latency guarantee is claimed.

---

## Technology stack

| Layer | Technology | Purpose |
|---|---|---|
| UI | Streamlit | Chat interface, multi-session navigation, uploads, and graph-state inspector |
| LLM | Google Gemini via `langchain-google-genai` | Routing, retrieval-agent tool selection, relevance decisions, query rewriting, claim-verification synthesis, and final answers |
| Embeddings | `gemini-embedding-001` | Task-aware document and query embeddings |
| Vector database | Qdrant Cloud | Session-scoped document chunks and vector search |
| RAG orchestration | LangGraph | State graph, conditional routing, tool execution, and checkpointing |
| LLM framework | LangChain | Chat models, tools, prompts, documents, loaders, and embeddings |
| Web search | Tavily | Current web information and claim-verification searches |
| Checkpoint storage | SQLite with LangGraph `SqliteSaver` | Persisted chat state, keyed by session/thread ID |
| Session metadata | JSON (`sessions.json`) | Session IDs, names, creation timestamps, and naming state |
| Local embedding cache | LangChain `CacheBackedEmbeddings` + `LocalFileStore` | Reuse previously generated embeddings |
| Dependency management | uv | Python environment and dependency lockfile |

### Gemini configuration

The application loads settings from the project-root `.env` file through `backend/config.py`.

| Environment variable | Purpose | Default / expected value |
|---|---|---|
| `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | Gemini authentication | Required |
| `GEMINI_CHAT_MODEL` | Gemini chat model | `gemini-3.5-flash-lite` |
| `GEMINI_MAX_RETRIES` | Model retry count | `1` |
| `GEMINI_TIMEOUT` | Model request timeout in seconds | `60` |
| `GEMINI_EMBEDDING_MODEL` | Embedding model | `gemini-embedding-001` |
| `GEMINI_EMBEDDING_DIM` | Embedding dimension | `3072` |
| `TAVILY_API_KEY` | Tavily web search | Required |
| `QDRANT_URL` | Qdrant Cloud cluster URL | Required |
| `QDRANT_API_KEY` | Qdrant Cloud authentication | Required |

Example `.env` file:

```env
GOOGLE_API_KEY=your-google-api-key
GOOGLE_GENAI_USE_VERTEXAI=false

GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_MAX_RETRIES=1
GEMINI_TIMEOUT=60

GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIM=3072

TAVILY_API_KEY=your-tavily-api-key
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key
```

Never commit the real `.env` file or expose API keys. The repository includes `.env.example` as a template.

---

## Repository layout

```text
PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers/
|
|-- app.py                    # Streamlit application, sessions, uploads, chat UI
|-- backend/
|   |-- __init__.py
|   |-- config.py             # Environment configuration and Gemini settings
|   |-- models.py             # Pydantic models for structured LLM outputs
|   |-- rag_graph.py          # LangGraph router, agent, tools, checks and answer node
|   |-- vector_store.py       # Gemini embeddings, cache and Qdrant operations
|   |-- paper_loader.py       # PDF, TXT, Markdown, web and ArXiv loaders
|   |-- btw_handler.py        # Separate /btw side-channel flow
|   |-- llm_utils.py          # Gemini content conversion and safe error helpers
|
|-- documents/                # Local evaluation/source documents
|-- evaluate.py               # RAG evaluation script
|-- goldens.json              # Evaluation test cases (when generated/provided)
|-- pyproject.toml            # Project dependencies and metadata
|-- uv.lock                   # Locked dependency resolution
|-- Dockerfile                # Container build definition (deployment validation pending)
|-- DOCKER_GUIDE.md           # Docker guidance
|-- sessions.json             # Runtime-created session metadata (not source code)
|-- checkpoints.db            # Runtime-created LangGraph SQLite checkpoints
|-- embedding_cache/          # Runtime embedding cache
|-- .env                      # Local secrets; do not commit
|-- .env.example              # Environment variable template
```

Runtime data files and directories are created when the application is used. Their presence in the tree depends on whether the app has been run locally.

---

## Session and document isolation

Each chat receives a UUID session ID.

| Component | Isolation mechanism |
|---|---|
| Chat history and graph state | LangGraph checkpoint `thread_id` equals the chat's session ID |
| Vector data | Each session uses a Qdrant collection named `papeer_<session_id_with_underscores>` |
| Sidebar session list | `sessions.json` maps session IDs to session names and creation timestamps |
| Loaded documents | Displayed from the Qdrant collection belonging to the active session |

This prevents the normal local chat workflow from retrieving papers belonging to a different session. It is **session isolation, not user authentication**. There is currently no login system, user-level access control, or multi-user security boundary.

### Persistence notes

- `sessions.json` stores session metadata.
- `checkpoints.db` stores the graph's conversation/checkpoint state.
- Qdrant Cloud stores document chunks, embeddings, and payload metadata.
- `embedding_cache/` stores local cached embeddings.
- Uploaded files are written to temporary local files for ingestion and then removed; the vector store contains the processed chunk content and metadata rather than the original uploaded PDF file.

Local SQLite/filesystem persistence is suitable for the current local personal-use workflow. Behaviour on hosted platforms, including what survives restarts or redeployments, has **not yet been fully validated** and is part of the deployment phase.

---

## Local setup

### Requirements

- Python 3.12 or a compatible version supported by the project
- [uv](https://docs.astral.sh/uv/)
- Gemini API key
- Tavily API key
- Qdrant Cloud URL and API key

### Windows PowerShell

```powershell
# Clone the repository
git clone https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers.git
cd PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

# Install project dependencies into the uv-managed environment
uv sync

# Create .env from the template and add your own API keys
Copy-Item .env.example .env

# Start the Streamlit app
uv run streamlit run app.py
```

### macOS / Linux

```bash
git clone https://github.com/atharva315/PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers.git
cd PaPEER-Personalised-Multisession-Agentic-RAG-for-Research-Papers

uv sync
cp .env.example .env
uv run streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

Using `uv run` automatically executes the command in the project's managed environment; manual virtual-environment activation is optional.

---

## Evaluation and current validation status

The repository includes `evaluate.py` and the evaluation inputs used by the project. The full evaluation workflow and its metrics should be run and reviewed as part of the upcoming RAG-improvement phase. A completed, reproducible evaluation result is not claimed in this README.

### Verified locally by the project owner

- Streamlit application starts locally with the Gemini/Qdrant/Tavily configuration.
- File ingestion and retrieval were exercised in the application.
- Multi-session chat selection and persisted chat history were exercised.
- Main chat displays one completed answer and one latest Graph State panel.
- Direct-answer, retrieval, and web-search paths were tested after the duplicate-answer fix.

### Still pending

- Systematic RAG evaluation and retrieval-quality improvements.
- Validation of the full claim-verification path and evaluation script.
- Docker build and container runtime validation.
- Hosted deployment testing on AWS and/or Streamlit Community Cloud.
- Hosted persistence, restart, resource usage, latency, and operational monitoring checks.

---

## Development roadmap

1. **RAG quality improvements** — improve document chunking, retrieval, relevance assessment, context construction, and answer grounding; evaluate each change against a baseline.
2. **RAG evaluation** — run repeatable tests for retrieval relevance, answer relevance, and faithfulness; document results.
3. **Docker validation** — build and test the existing container definition locally.
4. **Deployment** — compare Streamlit Community Cloud with Docker on AWS EC2, then validate persistence, secrets, reliability, latency, and cost.
5. **Monitoring and demo readiness** — prepare logs/metrics and a stable interview demonstration.

Only items described under “Features currently implemented” should be treated as existing functionality. Roadmap items are not yet claimed as completed.
