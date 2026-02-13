"""
CogniSupport v2 — Vector Store Manager
Handles ChromaDB creation, persistence, and retrieval with intelligent caching.
"""

import os
import shutil
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from data_loader import load_knowledge_base


def _get_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """Initialize the embedding model."""
    print(f"🔤 Loading embedding model: {model_name}")
    return HuggingFaceEmbeddings(model_name=model_name)


def get_retriever(
    knowledge_base_path: str,
    chroma_dir: str,
    embedding_model: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    k: int = 3,
    force_rebuild: bool = False,
):
    """
    Get a retriever backed by ChromaDB.

    If a persisted vector store already exists at `chroma_dir`, it is loaded
    directly (skipping re-embedding). Pass `force_rebuild=True` to re-index.

    Args:
        knowledge_base_path: Path to knowledge_base.json.
        chroma_dir: Directory to persist ChromaDB.
        embedding_model: HuggingFace model name for embeddings.
        chunk_size: Chunk size for text splitting.
        chunk_overlap: Overlap between chunks.
        k: Number of documents to retrieve per query.
        force_rebuild: If True, delete existing store and re-index.

    Returns:
        A LangChain retriever instance.
    """
    embeddings = _get_embeddings(embedding_model)

    # Force rebuild: wipe existing store
    if force_rebuild and os.path.exists(chroma_dir):
        print("🗑️  Force rebuild requested — deleting existing vector store...")
        shutil.rmtree(chroma_dir)

    # Load existing store if available
    if os.path.exists(chroma_dir) and os.listdir(chroma_dir):
        print(f"✅ Loading existing vector store from: {chroma_dir}")
        vectorstore = Chroma(
            persist_directory=chroma_dir,
            embedding_function=embeddings,
        )
    else:
        # Fresh indexing pipeline
        print("🆕 No existing vector store found — building from knowledge base...")
        documents = load_knowledge_base(
            filepath=knowledge_base_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=chroma_dir,
        )
        print(f"💾 Vector store persisted to: {chroma_dir}")

    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    print(f"🔍 Retriever ready (k={k}).")
    return retriever
