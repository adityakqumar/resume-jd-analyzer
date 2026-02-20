"""
Embedding generation and FAISS vector store management.
"""

from __future__ import annotations

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from app.config import Settings, get_settings, logger


def get_embedding_model(
    settings: Settings | None = None,
) -> HuggingFaceEmbeddings | OpenAIEmbeddings:
    """
    Return the configured embedding model.

    Uses HuggingFace sentence-transformers by default.
    Switches to OpenAI if the model name starts with 'text-embedding'.
    """
    settings = settings or get_settings()

    if settings.is_openai_embedding():
        logger.info(f"Using OpenAI embeddings: {settings.EMBEDDING_MODEL}")
        return OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )

    logger.info(f"Using HuggingFace embeddings: {settings.EMBEDDING_MODEL}")
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """
    Split text into semantic chunks using recursive character splitting.

    Args:
        text: The text to split.
        chunk_size: Maximum characters per chunk (default from settings).
        chunk_overlap: Overlap between chunks (default from settings).

    Returns:
        List of text chunks.
    """
    settings = get_settings()
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )

    chunks = splitter.split_text(text)
    logger.info(f"Split text into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap}).")
    return chunks


def build_faiss_index(
    chunks: list[str],
    embeddings: HuggingFaceEmbeddings | OpenAIEmbeddings | None = None,
) -> FAISS:
    """
    Build a FAISS vector store from text chunks.

    Args:
        chunks: List of text chunks.
        embeddings: Embedding model instance.

    Returns:
        FAISS vector store.
    """
    embeddings = embeddings or get_embedding_model()
    logger.info(f"Building FAISS index from {len(chunks)} chunks…")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    logger.info("FAISS index built successfully.")
    return vectorstore


def query_faiss(
    index: FAISS,
    query: str,
    k: int | None = None,
) -> list[tuple[str, float]]:
    """
    Query the FAISS index for similar chunks.

    Args:
        index: FAISS vector store.
        query: Query text.
        k: Number of results to return.

    Returns:
        List of (chunk_text, similarity_score) tuples.
    """
    k = k or get_settings().TOP_K
    results = index.similarity_search_with_score(query, k=k)
    return [(doc.page_content, float(score)) for doc, score in results]
