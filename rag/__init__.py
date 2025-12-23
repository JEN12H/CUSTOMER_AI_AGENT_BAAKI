"""
RAG (Retrieval-Augmented Generation) System for Customer Support Agent

A robust, production-ready RAG system built with LangChain that provides:
- Multi-source data ingestion (PDF, Web, Documents)
- Semantic chunking with Ollama/Groq embeddings
- Hybrid retrieval (Dense + Sparse) with re-ranking
- Answer generation using local or cloud LLMs

This package can be used as:
1. A Python library/tool for agents
2. A standalone REST API service

Quick Start:
    from rag import RAGService
    
    # Initialize
    service = RAGService()
    
    # Ingest knowledge
    service.ingest_pdf("docs/manual.pdf")
    service.ingest_url("https://docs.example.com/faq")
    
    # Query
    response = service.query("How do I reset my password?")
    print(response.answer)

As a LangChain Tool:
    from rag import create_rag_tool
    
    rag_tool = create_rag_tool()
    # Use in your agent's tool list

As an API Service:
    python -m rag.rag_service --serve --port 8000
"""

from .config import RAGConfig, get_config

# Data Ingestion
from .data_ingestion import (
    DataIngestionPipeline,
    PDFLoader,
    WebLoader,
    DocumentLoader,
    DirectoryLoader,
    IngestionResult,
    load_pdf,
    load_url,
    load_urls,
    load_document,
    load_directory,
)

# Embedding Generation
from .embedding_generator import (
    EmbeddingGenerator,
    SemanticChunker,
    VectorStoreManager,
    get_embedding_provider,
    chunk_documents,
    embed_and_store,
)

# Hybrid Retrieval
from .hybrid_retriever import (
    HybridRetriever,
    BM25Retriever,
    EnsembleRetriever,
    LLMReranker,
    CrossEncoderReranker,
    create_hybrid_retriever,
)

# RAG Service
from .rag_service import (
    RAGService,
    RAGResponse,
    create_rag_tool,
    create_rag_tools,
    create_api_app,
)

# Database (Supabase)
from .database import (
    SupabaseClient,
    CustomerDB,
    QueryDB,
    TicketDB,
    Priority,
    TicketStatus,
    get_db,
    should_create_ticket,
    classify_query_priority,
)

# Agent Tools
from .agent_tools import (
    CustomerSupportToolkit,
    RAGTools,
    TicketTools,
    QueryTrackingTools,
    ToolResult,
    get_all_tools,
    get_toolkit,
)

# AI Agent
from .customer_agent import (
    CustomerAgent,
    AgentConfig,
    AgentResponse,
    AgentState,
    create_agent,
    quick_handle,
)

# REST API
from .api import app as agent_api, run_server

__version__ = "1.0.0"
__all__ = [
    # Config
    "RAGConfig",
    "get_config",
    
    # Data Ingestion
    "DataIngestionPipeline",
    "PDFLoader",
    "WebLoader",
    "DocumentLoader",
    "DirectoryLoader",
    "IngestionResult",
    "load_pdf",
    "load_url",
    "load_urls",
    "load_document",
    "load_directory",
    
    # Embedding
    "EmbeddingGenerator",
    "SemanticChunker",
    "VectorStoreManager",
    "get_embedding_provider",
    "chunk_documents",
    "embed_and_store",
    
    # Retrieval
    "HybridRetriever",
    "BM25Retriever",
    "EnsembleRetriever",
    "LLMReranker",
    "CrossEncoderReranker",
    "create_hybrid_retriever",
    
    # Service
    "RAGService",
    "RAGResponse",
    "create_rag_tool",
    "create_rag_tools",
    "create_api_app",
    
    # Database
    "SupabaseClient",
    "CustomerDB",
    "QueryDB",
    "TicketDB",
    "Priority",
    "TicketStatus",
    "get_db",
    "should_create_ticket",
    "classify_query_priority",
    
    # Agent Tools
    "CustomerSupportToolkit",
    "RAGTools",
    "TicketTools",
    "QueryTrackingTools",
    "ToolResult",
    "get_all_tools",
    "get_toolkit",
    
    # AI Agent
    "CustomerAgent",
    "AgentConfig",
    "AgentResponse",
    "AgentState",
    "create_agent",
    "quick_handle",
    
    # REST API
    "agent_api",
    "run_server",
]

