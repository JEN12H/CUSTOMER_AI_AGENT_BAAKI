"""
RAG (Retrieval-Augmented Generation) System for Customer Support Agent

A robust, production-ready RAG system built with LangChain that provides:
- Multi-source data ingestion (PDF, Web, Documents)
- Semantic chunking with Ollama/Groq embeddings
- Hybrid retrieval (Dense + Sparse) with re-ranking
- Answer generation using local or cloud LLMs

This package can be used as:
1. A Python library/tool for agents

"""
from .config import RAGConfig, get_config
#DATA INGESTION IMPORTS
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

#EMBEDDING GENERATION IMPORTS 
from .embedding_generator import (
    EmbeddingGenerator,
    SemanticChunker,
    VectorStoreManager,
    get_embedding_provider,
    chunk_documents,
    embed_and_store,
)

#HYBRID RETRIEVAL IMPORTS
from .hybrid_retriever import (
    HybridRetriever,
    LLMReranker,
)

#RAG SERVICE IMPORTS
from .rag_service import (
    RAGService,
    RAGResponse,
    create_rag_tool,
)

#DATABASE(SUPABASE)IMPORTS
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

#AGENT TOOLS IMPORTS
from .agent_tools import (
    CustomerSupportToolkit,
    RAGTools,
    TicketTools,
    QueryTrackingTools,
    ToolResult,
    get_all_tools,
    get_toolkit,
)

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
    "LLMReranker",
    
    # Service
    "RAGService",
    "RAGResponse",
    "create_rag_tool",
    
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
]
