"""
agents/llm_factory.py
----------------------
Central factory to create LangChain LLM instances (ChatOpenAI)
configured for either OpenAI or a local Ollama endpoint.
"""

from __future__ import annotations

import os
from langchain_openai import ChatOpenAI

def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    """Create a ChatOpenAI instance based on environment configuration.
    
    Returns:
        ChatOpenAI instance pointed at either OpenAI or a local Ollama endpoint.
    """
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model = os.getenv("LLM_MODEL", "gpt-4o")
    base_url = os.getenv("LLM_BASE_URL", None)
    
    if provider == "ollama":
        api_key = os.getenv("OPENAI_API_KEY", "ollama")
        # Ollama supports the OpenAI-compatible v1 endpoint
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_base=base_url or "http://localhost:11434/v1",
            openai_api_key=api_key,
        )
    elif provider == "groq":
        from langchain_groq import ChatGroq
        api_key = os.getenv("GROQ_API_KEY")
        return ChatGroq(
            model_name=model,
            temperature=temperature,
            groq_api_key=api_key,
        )
    else:
        # Default to standard OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
        )
