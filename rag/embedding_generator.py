import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from .config import RAGConfig, get_config

logger = logging.getLogger(__name__)

#TEXT SPLITTERS
class SemanticChunker:

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        embedding_provider: Optional[Embeddings] = None
    ):
        self.config = config or get_config()
        self._embedding_provider = embedding_provider
    
    @property
    def embedding_provider(self) -> Embeddings:
        if self._embedding_provider is None:
            self._embedding_provider = get_embedding_provider(self.config)
        return self._embedding_provider
    
    def chunk_documents(self,documents: List[Document],method: str = "recursive") -> List[Document]:
        if method == "semantic":
            return self._semantic_split(documents)
        elif method == "token":
            return self._token_split(documents)
        else:
            return self._recursive_split(documents)
    
    def _recursive_split(self, documents: List[Document]) -> List[Document]:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False
        )
        chunks = splitter.split_documents(documents)

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_method"] = "recursive"
            chunk.metadata["chunk_size"] = len(chunk.page_content)
        
        logger.info(f"Recursive split: {len(documents)} docs -> {len(chunks)} chunks")
        return chunks
    
    def _semantic_split(self, documents: List[Document]) -> List[Document]:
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
        
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_method"] = "token"
            chunk.metadata["chunk_size"] = len(chunk.page_content)
        
        logger.info(f"Token split: {len(documents)} docs -> {len(chunks)} chunks")
        return chunks

#Embedding Providers
class OllamaEmbeddingProvider:
  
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
        return self.embeddings

class GroqEmbeddingProvider:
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
        return self.embeddings

def get_embedding_provider(config: Optional[RAGConfig] = None) -> Embeddings:

    config = config or get_config()
    
    if config.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(config).get_embeddings()
    elif config.embedding_provider == "groq":
        return GroqEmbeddingProvider(config).get_embeddings()
    else:
        return OllamaEmbeddingProvider(config).get_embeddings()

#VECTORSTORE DATABASE
class VectorStoreManager:
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        self._embeddings: Optional[Embeddings] = None
        self._vectorstore = None
        storage_path = Path(self.config.vector_store_path)
        storage_path.mkdir(parents=True, exist_ok=True)
    
    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = get_embedding_provider(self.config)
        return self._embeddings
    
    @property
    def vectorstore(self):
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
        if not documents:
            return []
        ids = self.vectorstore.add_documents(documents)
        logger.info(f"Added {len(documents)} documents to vector store")
        return ids
    
    def similarity_search(self,query: str,k: int = 10,filter: Optional[Dict] = None) -> List[Document]:
        return self.vectorstore.similarity_search(query=query,k=k,filter=filter)
    
    def similarity_search_with_score(self,query: str,k: int = 10,filter: Optional[Dict] = None) -> List[tuple]:
       return self.vectorstore.similarity_search_with_score(query=query,k=k,filter=filter)
    
    def delete_by_ids(self, ids: List[str]) -> bool:
        try:
            self.vectorstore.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from vector store")
            return True
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return False
    
    def get_retriever(self, search_kwargs: Optional[Dict] = None):
        search_kwargs = search_kwargs or {"k": self.config.top_k_retrieval}
        return self.vectorstore.as_retriever(search_kwargs=search_kwargs)
    
    def reset(self):
        try:
            self.vectorstore.delete_collection()
            self._vectorstore = None
            logger.warning("Vector store collection deleted")
        except Exception as e:
            logger.error(f"Failed to reset vector store: {e}")

#EMBEDDING GENERATION CLASS 
class EmbeddingGenerator:
    "CLASS FOR TRANSFORMING DOCUMENTS INTO VECTORS(EMBEDDINGS)"
    def __init__(self, config: Optional[RAGConfig] = None, chunk_method: str = "recursive"):
        self.config = config or get_config()
        self.chunk_method = chunk_method
        self.embeddings = get_embedding_provider(config)
        self.chunker = SemanticChunker(config, self.embeddings)
        self.vector_store = VectorStoreManager(config)
    
    def process_documents( self,documents: List[Document],chunk_method: Optional[str] = None) -> Dict:
        method = chunk_method or self.chunk_method
        
        chunks = self.chunker.chunk_documents(documents, method=method)

        ids = self.vector_store.add_documents(chunks)
        
        stats = {
            "documents_processed": len(documents),
            "chunks_created": len(chunks),
            "chunks_embedded": len(ids),
            "chunk_method": method
        }
        
        logger.info(f"Processed {len(documents)} documents into {len(chunks)} chunks")
        return stats
    
    def search(self,query: str,k: int = 10,filter: Optional[Dict] = None) -> List[Document]:
        return self.vector_store.similarity_search(query, k=k, filter=filter)
    
    def search_with_scores(self,query: str,k: int = 10,filter: Optional[Dict] = None) -> List[tuple]:
        return self.vector_store.similarity_search_with_score(query, k=k, filter=filter)
    
    def get_retriever(self, k: int = None):
        k = k or self.config.top_k_retrieval
        return self.vector_store.get_retriever(search_kwargs={"k": k})
    
#  CONVENIENCE FUNCTIONS
def chunk_documents(documents: List[Document],method: str = "recursive", config: Optional[RAGConfig] = None) -> List[Document]:
    chunker = SemanticChunker(config)
    return chunker.chunk_documents(documents, method=method)

def embed_and_store(documents: List[Document],config: Optional[RAGConfig] = None) -> Dict:
    generator = EmbeddingGenerator(config)
    return generator.process_documents(documents)

