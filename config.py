"""
CogniSupport v2 — Centralized Configuration
Loads and validates all environment variables and constants.
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings loaded from environment variables."""

    def __init__(self):
        # --- API Keys ---
        self.MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")

        # --- Model Configuration ---
        self.LLM_MODEL = "mistral-small-latest"
        self.EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
        self.TEMPERATURE = 0.5
        self.MAX_TOKENS = 512

        # --- Paths ---
        self.BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.KNOWLEDGE_BASE_PATH = os.path.join(self.BASE_DIR, "knowledge_base.json")
        self.CHROMA_DIR = os.path.join(self.BASE_DIR, "chroma_db")

        # --- Retrieval Settings ---
        self.CHUNK_SIZE = 1000
        self.CHUNK_OVERLAP = 200
        self.RETRIEVER_K = 3

        # --- Validation ---
        self._validate()

    def _validate(self):
        """Validate that all required settings are present."""
        errors = []

        if not self.MISTRAL_API_KEY or self.MISTRAL_API_KEY == "your_mistral_api_key_here":
            errors.append(
                "MISTRAL_API_KEY is missing or still set to placeholder. "
                "Get your key at https://console.mistral.ai and add it to .env"
            )

        if not os.path.exists(self.KNOWLEDGE_BASE_PATH):
            errors.append(
                f"Knowledge base not found at: {self.KNOWLEDGE_BASE_PATH}\n"
                "  Make sure knowledge_base.json exists in the project root."
            )

        if errors:
            print("\n❌ Configuration Errors:\n")
            for i, error in enumerate(errors, 1):
                print(f"  {i}. {error}")
            print()
            sys.exit(1)

    def __repr__(self):
        return (
            f"Settings(\n"
            f"  LLM_MODEL={self.LLM_MODEL!r},\n"
            f"  EMBEDDING_MODEL={self.EMBEDDING_MODEL!r},\n"
            f"  TEMPERATURE={self.TEMPERATURE},\n"
            f"  MAX_TOKENS={self.MAX_TOKENS},\n"
            f"  CHUNK_SIZE={self.CHUNK_SIZE},\n"
            f"  CHUNK_OVERLAP={self.CHUNK_OVERLAP},\n"
            f"  RETRIEVER_K={self.RETRIEVER_K},\n"
            f"  KNOWLEDGE_BASE_PATH={self.KNOWLEDGE_BASE_PATH!r},\n"
            f"  CHROMA_DIR={self.CHROMA_DIR!r}\n"
            f")"
        )


# Singleton instance
settings = Settings()
