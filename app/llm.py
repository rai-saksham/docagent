"""LLM provider factory."""

import os

from app import config


def _require(key: str):
    if not os.getenv(key):
        raise RuntimeError(f"{key} is not set. Add it to .env")


def get_llm():
    if config.LLM_PROVIDER == "groq":
        _require("GROQ_API_KEY")
        from langchain_groq import ChatGroq

        return ChatGroq(model=config.LLM_MODEL or "openai/gpt-oss-120b", temperature=0)
    if config.LLM_PROVIDER == "gemini":
        _require("GOOGLE_API_KEY")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=config.LLM_MODEL or "gemini-3.5-flash-lite")
    if config.LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.LLM_MODEL or "qwen2.5:7b",
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
        )
    raise RuntimeError(f"Unknown LLM_PROVIDER: {config.LLM_PROVIDER}")
