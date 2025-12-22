"""
Configuration management for the RAG system.

Supports environment variables and .env file loading.
"""

import os
from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class RAGConfig(BaseSettings):
    """
    RAG System Configuration.
    
    All settings can be overridden via environment variables.
    Example: RAG_OLLAMA_BASE_URL=http://localhost:11434
    """
    
    # ============== LLM Provider Settings ==============
    
    # Ollama Configuration
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama API base URL"
    )
    ollama_embedding_model: str = Field(
        default="nomic-embed-text",
        description="Ollama model for embeddings (nomic-embed-text, mxbai-embed-large)"
    )
    ollama_llm_model: str = Field(
        default="llama3.2",
        description="Ollama model for LLM tasks (re-ranking, answering)"
    )
    
    # Groq Configuration
    groq_api_key: Optional[str] = Field(
        default=None,
        description="Groq API key for cloud LLM/embeddings"
    )
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model for LLM tasks"
    )
    
    # Provider Priority
    embedding_provider: Literal["ollama", "groq"] = Field(
        default="ollama",
        description="Primary embedding provider"
    )
    llm_provider: Literal["ollama", "groq"] = Field(
        default="ollama",
        description="Primary LLM provider"
    )
    
    # ============== Chunking Settings ==============
    
    chunk_size: int = Field(
        default=512,
        description="Target chunk size in tokens"
    )
    chunk_overlap: int = Field(
        default=50,
        description="Overlap between chunks in tokens"
    )
    min_chunk_size: int = Field(
        default=100,
        description="Minimum chunk size to keep"
    )
    max_chunk_size: int = Field(
        default=1024,
        description="Maximum chunk size allowed"
    )
    semantic_threshold: float = Field(
        default=0.5,
        description="Similarity threshold for semantic chunking (0-1)"
    )
    
    # ============== Vector Store Settings ==============
    
    vector_store_path: str = Field(
        default="./data/vectorstore",
        description="Path for ChromaDB persistence"
    )
    collection_name: str = Field(
        default="customer_support_kb",
        description="ChromaDB collection name"
    )
    
    # ============== Retrieval Settings ==============
    
    top_k_retrieval: int = Field(
        default=10,
        description="Number of documents to retrieve initially"
    )
    top_k_rerank: int = Field(
        default=5,
        description="Number of documents after re-ranking"
    )
    dense_weight: float = Field(
        default=0.7,
        description="Weight for dense retrieval in hybrid (0-1)"
    )
    sparse_weight: float = Field(
        default=0.3,
        description="Weight for sparse retrieval in hybrid (0-1)"
    )
    enable_reranking: bool = Field(
        default=True,
        description="Enable LLM-based re-ranking"
    )
    
    # ============== Data Ingestion Settings ==============
    
    data_storage_path: str = Field(
        default="./data/documents",
        description="Path for storing ingested documents"
    )
    max_file_size_mb: int = Field(
        default=50,
        description="Maximum file size for ingestion in MB"
    )
    supported_extensions: list = Field(
        default=[".pdf", ".docx", ".doc", ".txt", ".md", ".html"],
        description="Supported file extensions"
    )
    
    # ============== Web Scraping Settings ==============
    
    web_request_timeout: int = Field(
        default=30,
        description="Timeout for web requests in seconds"
    )
    web_rate_limit_delay: float = Field(
        default=1.0,
        description="Delay between web requests in seconds"
    )
    
    # ============== Service Settings ==============
    
    api_host: str = Field(
        default="0.0.0.0",
        description="API server host"
    )
    api_port: int = Field(
        default=8000,
        description="API server port"
    )
    log_level: str = Field(
        default="INFO",
        description="Logging level"
    )
    
    class Config:
        env_prefix = "RAG_"
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


def get_config() -> RAGConfig:
    """Get RAG configuration instance."""
    return RAGConfig()


# Global config instance
config = get_config()
