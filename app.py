"""
CogniSupport v2 — Gradio Web Interface
Main entry point for the application.
"""

import sys
import uuid
import gradio as gr

# Fix Windows console encoding for emoji/unicode output
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ─── Lazy initialization (avoid import-time side effects) ────────────────────

_chain = None
_settings = None


def _initialize():
    """Initialize the RAG pipeline on first use."""
    global _chain, _settings

    if _chain is not None:
        return  # Already initialized

    from config import settings
    from vector_store import get_retriever
    from rag_chain import build_rag_chain

    _settings = settings

    print("\n" + "=" * 60)
    print("  🚀 CogniSupport v2 — Starting up...")
    print("=" * 60 + "\n")

    # Build retriever
    retriever = get_retriever(
        knowledge_base_path=settings.KNOWLEDGE_BASE_PATH,
        chroma_dir=settings.CHROMA_DIR,
        embedding_model=settings.EMBEDDING_MODEL,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        k=settings.RETRIEVER_K,
    )

    # Build RAG chain
    _chain = build_rag_chain(
        retriever=retriever,
        api_key=settings.MISTRAL_API_KEY,
        model=settings.LLM_MODEL,
        temperature=settings.TEMPERATURE,
        max_tokens=settings.MAX_TOKENS,
    )

    print("\n✅ CogniSupport is ready!\n")


# ─── Chat Handler ────────────────────────────────────────────────────────────

def chat(message: str, history: list, session_id: str) -> str:
    """
    Process a user message through the RAG chain.

    Args:
        message: The user's input text.
        history: Gradio chat history (list of [user, assistant] pairs).
        session_id: Unique session identifier.

    Returns:
        The assistant's response string.
    """
    _initialize()

    if not message.strip():
        return "Please type a message to get started! 😊"

    try:
        response = _chain.invoke(
            {"input": message, "context": ""},
            config={"configurable": {"session_id": session_id}},
        )
        return response["answer"]
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        return (
            "I'm sorry, I encountered an error while processing your request. "
            "Please try again in a moment."
        )


# ─── Gradio UI ───────────────────────────────────────────────────────────────

def create_app() -> gr.Blocks:
    """Create and configure the Gradio application."""

    custom_css = """
        .header { text-align: center; padding: 20px 0; }
        .header h1 { margin: 0; font-size: 2em; color: #f97316; }
        .header p { color: #9a9a9a; margin-top: 5px; }
        footer { display: none !important; }
    """
    custom_theme = gr.themes.Soft(
        primary_hue="orange",
        secondary_hue="stone",
        neutral_hue="stone",
        font=gr.themes.GoogleFont("Inter"),
    )

    with gr.Blocks(
        title="CogniSupport  Customer Service AI",
    ) as app:

        # Header
        gr.HTML(
            """
            <div class="header">
                <h1>CogniSupport</h1>
                <p>AI-Powered Customer Support | Ask me anything about our services</p>
            </div>
            """
        )

        # Session state
        session_id = gr.State(value=lambda: str(uuid.uuid4()))

        # Chat interface
        GREETING = (
            "Hi! I'm CogniSupport, your AI customer service assistant. 👋\n"
            "I can help you with questions about membership, payments, returns, shipping, and more.\n\n"
            "How can I help you today?"
        )

        chatbot = gr.Chatbot(
            value=[{"role": "assistant", "content": GREETING}],
            height=500,
            show_label=False,
        )

        with gr.Row():
            msg = gr.Textbox(
                placeholder="Type your question here...",
                show_label=False,
                scale=9,
                container=False,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)

        with gr.Row():
            clear_btn = gr.Button("🗑️ Clear Chat", size="sm")

        # ── Event handlers ──

        def user_submit(message, history, sid):
            """Handle user message submission."""
            if not message.strip():
                return "", history, sid

            # Add user message
            history = history + [{"role": "user", "content": message}]

            # Get bot response
            bot_response = chat(message, history, sid)
            history = history + [{"role": "assistant", "content": bot_response}]

            return "", history, sid

        def clear_chat(sid):
            """Clear chat and reset session."""
            from session_manager import clear_session
            clear_session(sid)
            new_sid = str(uuid.uuid4())
            return (
                [{"role": "assistant", "content": "Hi! I'm CogniSupport, your AI customer service assistant. 👋\nHow can I help you today?"}],
                new_sid,
            )

        # Bind events
        msg.submit(
            user_submit,
            inputs=[msg, chatbot, session_id],
            outputs=[msg, chatbot, session_id],
        )
        send_btn.click(
            user_submit,
            inputs=[msg, chatbot, session_id],
            outputs=[msg, chatbot, session_id],
        )
        clear_btn.click(
            clear_chat,
            inputs=[session_id],
            outputs=[chatbot, session_id],
        )

        # Footer info
        gr.HTML(
            """
            <div style="text-align: center; padding: 10px; color: #9ca3af; font-size: 0.85em;">
                Made by Harsh Raj Mishra · <a href="https://github.com/harshify" target="_blank" style="color: #9ca3af; text-decoration: none;">
            Github
        </a> 
            </div>
            """
        )

    return app, custom_theme, custom_css


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _initialize()
    app, theme, css = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
        theme=theme,
        css=css,
    )
