# 🧠 CogniSupport - AI Customer Support Chatbot

A professional **Retrieval-Augmented Generation (RAG)** chatbot for customer support, powered by **Mistral AI**, **LangChain**, and **ChromaDB**. Answers are grounded in your official knowledge base - no hallucinations.

![Python](https://img.shields.io/badge/python-3.10+-blue?logo=python&logoColor=white)
![RAG](https://img.shields.io/badge/technique-RAG-red)
![LangChain](https://img.shields.io/badge/powered%20by-LangChain-blue)
![Mistral AI](https://img.shields.io/badge/LLM-Mistral%20AI-orange)
![Chroma](https://img.shields.io/badge/vector%20db-Chroma-purple)
![Gradio](https://img.shields.io/badge/interface-Gradio-orange?logo=gradio&logoColor=white)

---

## 🚀 Features

- **JSON Knowledge Base** -> Load customer support FAQ from structured JSON files
- **Semantic Search** -> Vector embeddings for intelligent document retrieval
- **Conversation Memory** -> Multi-turn context maintained across messages
- **Gradio Web UI** -> Clean, professional chat interface
- **Session Management** -> Unique sessions per user with independent histories
- **Smart Caching** -> Vector store persists to disk; no re-indexing on restart

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Gradio Web  UI                         │
│                   (app.py — port 7860)                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
              ┌────────▼────────┐
              │   RAG Chain     │ ← rag_chain.py
              │  (2-stage)      │
              └───┬─────────┬───┘
                  │         │
    ┌─────────────▼──┐   ┌──▼──────────────┐
    │ History-Aware  │   │  QA Generation  │
    │  Retriever     │   │  (Mistral AI)   │
    └───────┬────────┘   └─────────────────┘
            │
   ┌────────▼────────┐
   │  ChromaDB       │ ← vector_store.py
   │  Vector Store   │
   └────────┬────────┘
            │
   ┌────────▼────────┐
   │  JSON Loader    │ ← data_loader.py
   │  + Splitter     │
   └────────┬────────┘
            │
   ┌────────▼────────┐
   │ knowledge_base  │
   │    .json        │
   └─────────────────┘
```

### Indexing Phase (one-time)

1. Parse JSON knowledge base into LangChain Documents with metadata
2. Split into chunks (1000 chars, 200 overlap)
3. Embed using `sentence-transformers/all-MiniLM-L6-v2`
4. Persist in ChromaDB (cached — skipped on subsequent runs)

### Query Phase (per message)

1. Rewrite question using chat history → standalone query
2. Retrieve top-k relevant documents from ChromaDB
3. Generate response using Mistral AI with retrieved context
4. Store conversation in session history

---

## 📁 Project Structure

```
v2/
├── app.py                  # Gradio UI entry point
├── config.py               # Centralized configuration
├── data_loader.py          # JSON → LangChain Documents
├── vector_store.py         # ChromaDB with smart caching
├── rag_chain.py            # Two-stage RAG + memory
├── session_manager.py      # Multi-session management
├── knowledge_base.json     # Customer support FAQ
├── requirements.txt        # Dependencies
├── .env.example            # API key template
├── .env                    # Your API keys (gitignored)
└── README.md               # This file
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
cd v2
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Set Up API Key

```bash
copy .env.example .env
```

Edit `.env` and add your Mistral AI API key:

```
MISTRAL_API_KEY=your_actual_key_here
```

> Get a free API key at [console.mistral.ai](https://console.mistral.ai)

### 3. Run

```bash
python app.py
```

Open **http://localhost:7860** in your browser.

---

## 🔧 Configuration

All settings are in `config.py`:

| Setting           | Default                | Description                   |
| ----------------- | ---------------------- | ----------------------------- |
| `LLM_MODEL`       | `mistral-small-latest` | Mistral model (131k context)  |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2`     | Sentence-transformer model    |
| `TEMPERATURE`     | `0.5`                  | Response randomness           |
| `MAX_TOKENS`      | `512`                  | Max response length           |
| `CHUNK_SIZE`      | `1000`                 | Text chunk size               |
| `CHUNK_OVERLAP`   | `200`                  | Overlap between chunks        |
| `RETRIEVER_K`     | `3`                    | Documents retrieved per query |

---

## 📊 Knowledge Base Format

```json
{
  "knowledge_base": [
    {
      "category": "MEMBERSHIP & ACCOUNT",
      "questions": [
        {
          "question": "How do I create an account?",
          "answer": "To create an account, visit our website..."
        }
      ]
    }
  ]
}
```

To update the knowledge base, edit `knowledge_base.json` and delete the `chroma_db/` folder to trigger re-indexing.

---

## 📝 Future Enhancements

- Multilingual support
- Support for multiple file formats (JSON, TXT, CSV)
- Admin panel to manage knowledge base
- Response confidence scoring
- Analytics dashboard

---
