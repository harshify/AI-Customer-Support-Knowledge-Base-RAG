"""
CogniSupport v2 — RAG Chain
Two-stage Retrieval-Augmented Generation chain with conversational memory.

Built with langchain_core primitives for compatibility with LangChain 1.x.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_mistralai import ChatMistralAI
from session_manager import get_session_history


# ─── Prompt Templates ───────────────────────────────────────────────────────────

# Stage 1: Rewrite user question using chat history into a standalone query
CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Given the chat history and the latest user question, "
        "reformulate the question so it can be understood without the chat history. "
        "Do NOT answer the question — just rewrite it as a standalone question."
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Stage 2: Answer the question using retrieved context
QA_SYSTEM_PROMPT = (
    "You are CogniSupport, a professional and friendly customer support assistant. "
    "Use ONLY the following retrieved context to answer the user's question. "
    "Follow these rules strictly:\n"
    "- If the answer is in the context, respond concisely in 3-5 sentences.\n"
    "- If the answer is NOT in the context, say: "
    "'I'm sorry, I don't have information about that in my knowledge base. "
    "Please contact our support team for further assistance.'\n"
    "- If the user is reporting a problem or complaint, show empathy and understanding.\n"
    "- Be professional, clear, and helpful at all times.\n"
    "\n"
    "Context:\n{context}"
)

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", QA_SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


# ─── Helper Functions ────────────────────────────────────────────────────────────

def _format_docs(docs):
    """Format retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


# ─── Chain Builder ───────────────────────────────────────────────────────────────

def build_rag_chain(
    retriever,
    api_key: str,
    model: str = "mistral-small-latest",
    temperature: float = 0.5,
    max_tokens: int = 512,
):
    """
    Build a conversational RAG chain with message history.

    Uses langchain_core primitives for maximum compatibility.

    Args:
        retriever: The vector store retriever.
        api_key: Mistral AI API key.
        model: Mistral model name.
        temperature: Sampling temperature.
        max_tokens: Maximum response tokens.

    Returns:
        A RunnableWithMessageHistory that can be invoked with
        {"input": "...", "context": ""} and config={"configurable": {"session_id": "..."}}.
    """
    # Initialize LLM
    llm = ChatMistralAI(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # --- Stage 1: History-aware retriever ---
    # If there's chat history, rewrite the question to be standalone.
    # If there's no history, just pass through the original question.
    contextualize_chain = CONTEXTUALIZE_PROMPT | llm | StrOutputParser()

    def _retrieve_with_history(inputs):
        """Rewrite the question using history, then retrieve docs."""
        chat_history = inputs.get("chat_history", [])
        user_input = inputs["input"]

        # If there IS chat history, rewrite the question first
        if chat_history:
            standalone_question = contextualize_chain.invoke({
                "chat_history": chat_history,
                "input": user_input,
            })
        else:
            standalone_question = user_input

        # Retrieve relevant documents using the (possibly rewritten) question
        docs = retriever.invoke(standalone_question)
        return docs

    # --- Stage 2: QA generation chain ---
    qa_chain = QA_PROMPT | llm | StrOutputParser()

    # --- Full RAG pipeline ---
    def _full_rag(inputs):
        """Run the full two-stage RAG pipeline."""
        # Stage 1: Retrieve with history awareness
        docs = _retrieve_with_history(inputs)
        context = _format_docs(docs)

        # Stage 2: Generate answer from context
        answer = qa_chain.invoke({
            "context": context,
            "chat_history": inputs.get("chat_history", []),
            "input": inputs["input"],
        })

        return {"input": inputs["input"], "answer": answer, "context": context}

    rag_chain = RunnableLambda(_full_rag)

    # Wrap with message history
    conversational_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    print("🤖 RAG chain built successfully.")
    return conversational_chain
