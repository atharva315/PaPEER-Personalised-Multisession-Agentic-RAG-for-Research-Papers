
import os

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from backend.config import (
    PROJECT_ROOT,
    GOOGLE_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_DIM,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

EMBEDDING_DIM = GEMINI_EMBEDDING_DIM

# --------------------------------------------------
# Gemini task-aware embedding adapter
# --------------------------------------------------

class GeminiTaskAwareEmbeddings(Embeddings):
    """
    Uses separate Gemini retrieval task types for
    document ingestion and query embedding.
    """

    def __init__(self):
        self.model = GoogleGenerativeAIEmbeddings(
            model=GEMINI_EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
            output_dimensionality=EMBEDDING_DIM,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.embed_documents(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIM,
        )

    def embed_query(self, text: str) -> list[float]:
        return self.model.embed_query(
            text,
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBEDDING_DIM,
        )


# --------------------------------------------------
# Embedding cache
# --------------------------------------------------

base_embeddings = GeminiTaskAwareEmbeddings()

embedding_file_store = LocalFileStore(
    str(PROJECT_ROOT / "embedding_cache")
)

embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=f"{GEMINI_EMBEDDING_MODEL}-{EMBEDDING_DIM}",
    query_embedding_cache=True,
    key_encoder="blake2b",
)


# --------------------------------------------------
# Qdrant client
# --------------------------------------------------

qdrant_client = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    timeout=120,
)


# --------------------------------------------------
# Session collections
# --------------------------------------------------

def get_collection_name(session_id: str) -> str:
    return f"papeer_{session_id.replace('-', '_')}"


def get_vectorstore(session_id: str) -> QdrantVectorStore:
    collection_name = get_collection_name(session_id)

    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE,
            ),
        )

    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embeddings,
    )


# --------------------------------------------------
# Public API
# --------------------------------------------------

def add_paper(docs: list[Document], session_id: str) -> None:
    get_vectorstore(session_id).add_documents(docs)


def list_papers(session_id: str) -> list[str]:
    collection_name = get_collection_name(session_id)

    if not qdrant_client.collection_exists(collection_name):
        return []

    seen: set[str] = set()
    titles: list[str] = []
    offset = None

    while True:
        points, offset = qdrant_client.scroll(
            collection_name=collection_name,
            with_payload=True,
            limit=100,
            offset=offset,
        )

        for point in points:
            title = (
                (point.payload or {})
                .get("metadata", {})
                .get("title")
            )

            if title and title not in seen:
                seen.add(title)
                titles.append(title)

        if offset is None:
            break

    return titles


def search(
    query: str,
    session_id: str,
    k: int = 4,
) -> list[Document]:
    return get_vectorstore(session_id).similarity_search(
        query,
        k=k,
    )
