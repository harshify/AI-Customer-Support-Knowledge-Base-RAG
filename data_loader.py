"""
CogniSupport v2 — JSON Knowledge Base Loader
Parses the knowledge base JSON file into LangChain Document objects.
"""

import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_knowledge_base(filepath: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Document]:
    """
    Load a JSON knowledge base and convert it into chunked LangChain Documents.

    Args:
        filepath: Path to the knowledge_base.json file.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of Document objects ready for embedding.

    Raises:
        FileNotFoundError: If the JSON file doesn't exist.
        ValueError: If the JSON structure is invalid.
    """
    # 1. Read and parse JSON
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in knowledge base file: {e}")

    # 2. Validate structure
    if "knowledge_base" not in data:
        raise ValueError(
            "Invalid knowledge base format: missing 'knowledge_base' key. "
            "Expected format: {\"knowledge_base\": [{\"category\": \"...\", \"questions\": [...]}]}"
        )

    # 3. Convert Q&A pairs to Documents
    documents = []
    for category_block in data["knowledge_base"]:
        category = category_block.get("category", "General")
        questions = category_block.get("questions", [])

        if not isinstance(questions, list):
            raise ValueError(f"'questions' in category '{category}' must be a list.")

        for qa in questions:
            question = qa.get("question", "").strip()
            answer = qa.get("answer", "").strip()

            if not question or not answer:
                continue  # Skip incomplete entries

            doc = Document(
                page_content=f"Q: {question}\nA: {answer}",
                metadata={
                    "category": category,
                    "source": "knowledge_base.json",
                    "question": question,
                },
            )
            documents.append(doc)

    if not documents:
        raise ValueError("Knowledge base is empty — no valid Q&A pairs found.")

    print(f"📚 Loaded {len(documents)} Q&A pairs from knowledge base.")

    # 4. Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"🔪 Split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap}).")

    return chunks
