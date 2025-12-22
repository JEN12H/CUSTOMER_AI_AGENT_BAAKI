"""
Embedding Generator Module for RAG System.

Uses LangChain components for:
- Semantic text splitting (RecursiveCharacterTextSplitter, SemanticChunker)
- Embedding generation (OllamaEmbeddings, sentence-transformers)
- Vector store management (Chroma)

This module provides efficient chunking and embedding for 
customer support knowledge bases.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import RAGConfig, get_config

# Configure logging
logger = logging.getLogger(__name__)


# ============== Text Splitters ==============

class SemanticChunker:
    """
    Semantic text chunking using LangChain splitters.
    
    Provides multiple chunking strategies:
    - Recursive: Respects document structure (paragraphs, sentences)
    - Semantic: Groups semantically similar text (requires embeddings)
    - Token-based: Splits by token count for LLM context limits
    """
    
    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        embedding_provider: Optional[Embeddings] = None
    ):
        self.config = config or get_config()
        self._embedding_provider = embedding_provider
    
    @property
    def embedding_provider(self) -> Embeddings:
        """Lazy load embedding provider."""
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider(self.config)
        return self._embedding_provider
    
    def chunk_documents(
        self,
        documents: List[Document],
        method: str = "recursive"
    ) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of LangChain Document objects
            method: Chunking method - "recursive", "semantic", or "token"
            
        Returns:
            List of chunked Document objects
        """
        if method == "semantic":
            return self._semantic_split(documents)
        elif method == "token":
            return self._token_split(documents)
        else:  # Default to recursive
            return self._recursive_split(documents)
    
    def _recursive_split(self, documents: List[Document]) -> List[Document]:
        """
        Split using RecursiveCharacterTextSplitter.
        
        This is the recommended splitter for most use cases.
        It respects document structure by trying multiple separators.
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False
        )
        
        chunks = splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_method"] = "recursive"
            chunk.metadata["chunk_size"] = len(chunk.page_content)
        
        logger.info(f"Recursive split: {len(documents)} docs -> {len(chunks)} chunks")
        return chunks
    
    def _semantic_split(self, documents: List[Document]) -> List[Document]:
        """
        Split using SemanticChunker (embedding-based).
        
        Groups semantically similar sentences together.
        More accurate but slower due to embedding generation.
        """
        try:
            from langchain_experimental.text_splitter import SemanticChunker as LCSemanticChunker
        except ImportError:
            logger.warning("langchain-experimental not installed, falling back to recursive")
            return self._recursive_split(documents)
        
        try:
            splitter = LCSemanticChunker(
                embeddings=self.embedding_provider,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=self.config.semantic_threshold * 100
            )
            
            chunks = splitter.split_documents(documents)
            
            # Add chunk metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = i
                chunk.metadata["chunk_method"] = "semantic"
                chunk.metadata["chunk_size"] = len(chunk.page_content)
            
            logger.info(f"Semantic split: {len(documents)} docs -> {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.warning(f"Semantic chunking failed: {e}, falling back to recursive")
            return self._recursive_split(documents)
    
    def _token_split(self, documents: List[Document]) -> List[Document]:
        """
        Split by token count using tiktoken.
        
        Useful when you need precise token control for LLM context.
        """
        try:
            from langchain_text_splitters import TokenTextSplitter
        except ImportError:
            logger.warning("TokenTextSplitter not available, falling back to recursive")
            return self._recursive_split(documents)
        
        splitter = TokenTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )
        
        chunks = splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_method"] = "token"
            chunk.metadata["chunk_size"] = len(chunk.page_content)
        
        logger.info(f"Token split: {len(documents)} docs -> {len(chunks)} chunks")
        return chunks


# ============== Embedding Providers ==============

class OllamaEmbeddingProvider:
    """
    Ollama embeddings using LangChain's OllamaEmbeddings.
    
    Supports local models like:
    - nomic-embed-text (768 dimensions)
    - mxbai-embed-large (1024 dimensions)
    - all-minilm (384 dimensions)
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError:
            raise ImportError("Install langchain-ollama: pip install langchain-ollama")
        
        self.embeddings = OllamaEmbeddings(
            model=self.config.ollama_embedding_model,
            base_url=self.config.ollama_base_url
        )
    
    def get_embeddings(self) -> Embeddings:
        """Get the LangChain Embeddings object."""
        return self.embeddings


class GroqEmbeddingProvider:
    """
    Embeddings for Groq users.
    
    Since Groq doesn't have native embedding models, this uses
    HuggingFace sentence-transformers as a fallback.
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        except ImportError:
            raise ImportError(
                "Install sentence-transformers: pip install sentence-transformers"
            )
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    
    def get_embeddings(self) -> Embeddings:
        """Get the LangChain Embeddings object."""
        return self.embeddings


def get_embedding_provider(config: Optional[RAGConfig] = None) -> Embeddings:
    """
    Get the appropriate embedding provider based on configuration.
    
    Returns a LangChain Embeddings object.
    """
    config = config or get_config()
    
    if config.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(config).get_embeddings()
    elif config.embedding_provider == "groq":
        return GroqEmbeddingProvider(config).get_embeddings()
    else:
        # Default to Ollama
        return OllamaEmbeddingProvider(config).get_embeddings()


# ============== Vector Store Manager ==============

class VectorStoreManager:
    """
    Manages vector storage using LangChain's Chroma integration.
    
    Features:
    - Persistent storage
    - Similarity search
    - Metadata filtering
    - Document management
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        self._embeddings: Optional[Embeddings] = None
        self._vectorstore = None
        
        # Ensure storage directory exists
        storage_path = Path(self.config.vector_store_path)
        storage_path.mkdir(parents=True, exist_ok=True)
    
    @property
    def embeddings(self) -> Embeddings:
        """Lazy load embeddings."""
        if self._embeddings is None:
            self._embeddings = get_embedding_provider(self.config)
        return self._embeddings
    
    @property
    def vectorstore(self):
        """Get or create the Chroma vectorstore."""
        if self._vectorstore is None:
            try:
                from langchain_chroma import Chroma
            except ImportError:
                raise ImportError("Install langchain-chroma: pip install langchain-chroma")
            
            self._vectorstore = Chroma(
                collection_name=self.config.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.config.vector_store_path
            )
        return self._vectorstore
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of LangChain Document objects
            
        Returns:
            List of document IDs
        """
        if not documents:
            return []
        
        # Add documents and get IDs
        ids = self.vectorstore.add_documents(documents)
        
        logger.info(f"Added {len(documents)} documents to vector store")
        return ids
    
    def similarity_search(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict] = None
    ) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of similar documents
        """
        return self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter
        )
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict] = None
    ) -> List[tuple]:
        """
        Search for similar documents with relevance scores.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of (document, score) tuples
        """
        return self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter
        )
    
    def delete_by_ids(self, ids: List[str]) -> bool:
        """Delete documents by their IDs."""
        try:
            self.vectorstore.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from vector store")
            return True
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return False
    
    def get_retriever(self, search_kwargs: Optional[Dict] = None):
        """
        Get a LangChain retriever for this vector store.
        
        Useful for integration with LangChain chains and agents.
        """
        search_kwargs = search_kwargs or {"k": self.config.top_k_retrieval}
        return self.vectorstore.as_retriever(search_kwargs=search_kwargs)
    
    def get_stats(self) -> Dict:
        """Get vector store statistics."""
        try:
            count = self.vectorstore._collection.count()
        except Exception:
            count = "unknown"
        
        return {
            "collection_name": self.config.collection_name,
            "persist_directory": self.config.vector_store_path,
            "document_count": count,
            "embedding_model": self.config.ollama_embedding_model
        }
    
    def reset(self):
        """Reset the vector store (delete all data)."""
        try:
            self.vectorstore.delete_collection()
            self._vectorstore = None
            logger.warning("Vector store collection deleted")
        except Exception as e:
            logger.error(f"Failed to reset vector store: {e}")


# ============== Embedding Generator (Main Class) ==============

class EmbeddingGenerator:
    """
    Main class for processing documents into embeddings.
    
    Combines:
    - Semantic/recursive text chunking
    - Embedding generation via Ollama or HuggingFace
    - Vector storage via ChromaDB
    
    Usage:
        generator = EmbeddingGenerator()
        
        # Process documents
        stats = generator.process_documents(documents)
        
        # Search
        results = generator.search("How to reset password?")
        
        # Get retriever for LangChain chains
        retriever = generator.get_retriever()
    """
    
    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        chunk_method: str = "recursive"
    ):
        self.config = config or get_config()
        self.chunk_method = chunk_method
        
        # Initialize components
        self.embeddings = get_embedding_provider(config)
        self.chunker = SemanticChunker(config, self.embeddings)
        self.vector_store = VectorStoreManager(config)
    
    def process_documents(
        self,
        documents: List[Document],
        chunk_method: Optional[str] = None
    ) -> Dict:
        """
        Process documents: chunk, embed, and store.
        
        Args:
            documents: List of LangChain Document objects
            chunk_method: Override default chunking method
            
        Returns:
            Processing statistics
        """
        method = chunk_method or self.chunk_method
        
        # Chunk documents
        chunks = self.chunker.chunk_documents(documents, method=method)
        
        # Add to vector store (embeddings generated automatically)
        ids = self.vector_store.add_documents(chunks)
        
        stats = {
            "documents_processed": len(documents),
            "chunks_created": len(chunks),
            "chunks_embedded": len(ids),
            "chunk_method": method
        }
        
        logger.info(f"Processed {len(documents)} documents into {len(chunks)} chunks")
        return stats
    
    def search(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict] = None
    ) -> List[Document]:
        """Search for similar content."""
        return self.vector_store.similarity_search(query, k=k, filter=filter)
    
    def search_with_scores(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict] = None
    ) -> List[tuple]:
        """Search with relevance scores."""
        return self.vector_store.similarity_search_with_score(query, k=k, filter=filter)
    
    def get_retriever(self, k: int = None):
        """Get a LangChain retriever."""
        k = k or self.config.top_k_retrieval
        return self.vector_store.get_retriever(search_kwargs={"k": k})
    
    def get_stats(self) -> Dict:
        """Get generator statistics."""
        return {
            "embedding_provider": self.config.embedding_provider,
            "chunk_method": self.chunk_method,
            **self.vector_store.get_stats()
        }


# ============== Convenience Functions ==============

def chunk_documents(
    documents: List[Document],
    method: str = "recursive",
    config: Optional[RAGConfig] = None
) -> List[Document]:
    """Convenience function to chunk documents."""
    chunker = SemanticChunker(config)
    return chunker.chunk_documents(documents, method=method)


def embed_and_store(
    documents: List[Document],
    config: Optional[RAGConfig] = None
) -> Dict:
    """Convenience function to embed and store documents."""
    generator = EmbeddingGenerator(config)
    return generator.process_documents(documents)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create a test document
    doc = Document(
        page_content="This is a test document about customer support. "
                     "It explains how to handle common issues. "
                     "Password resets are the most common request.",
        metadata={"source": "test", "type": "example"}
    )
    
    # Process
    generator = EmbeddingGenerator()
    stats = generator.process_documents([doc])
    print(f"Processing stats: {stats}")
    
    # Search
    results = generator.search("password reset")
    print(f"Found {len(results)} results")
