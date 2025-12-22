"""
Hybrid Retriever Module for RAG System.

Uses LangChain components for hybrid retrieval:
- Dense retrieval via vector similarity (Chroma)
- Sparse retrieval via BM25
- Ensemble retrieval with rank fusion
- LLM-based re-ranking

This provides robust retrieval for customer support queries.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from .config import RAGConfig, get_config
from .embedding_generator import VectorStoreManager, get_embedding_provider

# Configure logging
logger = logging.getLogger(__name__)


# ============== BM25 Retriever ==============

class BM25Retriever(BaseRetriever):
    """
    BM25-based sparse retriever using rank_bm25.
    
    BM25 is a keyword-based ranking function that works well
    for exact term matching, complementing dense retrieval.
    """
    
    documents: List[Document] = Field(default_factory=list)
    k: int = Field(default=10)
    bm25: Any = Field(default=None)
    preprocess_func: Optional[Callable[[str], List[str]]] = Field(default=None)
    
    class Config:
        arbitrary_types_allowed = True
    
    @classmethod
    def from_documents(
        cls,
        documents: List[Document],
        k: int = 10,
        preprocess_func: Optional[Callable[[str], List[str]]] = None
    ) -> "BM25Retriever":
        """
        Create a BM25Retriever from documents.
        
        Args:
            documents: List of documents to index
            k: Number of documents to retrieve
            preprocess_func: Optional function to preprocess text
            
        Returns:
            Configured BM25Retriever instance
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError("Install rank-bm25: pip install rank-bm25")
        
        # Default preprocessing: lowercase and split
        if preprocess_func is None:
            preprocess_func = lambda x: x.lower().split()
        
        # Tokenize all documents
        texts = [doc.page_content for doc in documents]
        tokenized_texts = [preprocess_func(text) for text in texts]
        
        # Create BM25 index
        bm25 = BM25Okapi(tokenized_texts)
        
        return cls(
            documents=documents,
            k=k,
            bm25=bm25,
            preprocess_func=preprocess_func
        )
    
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        """Retrieve documents relevant to the query."""
        if not self.bm25 or not self.documents:
            return []
        
        # Tokenize query
        tokenized_query = self.preprocess_func(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k document indices
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:self.k]
        
        # Return documents with scores in metadata
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include if there's some relevance
                doc = self.documents[idx].copy()
                doc.metadata["bm25_score"] = float(scores[idx])
                results.append(doc)
        
        return results


# ============== Ensemble Retriever ==============

class EnsembleRetriever(BaseRetriever):
    """
    Ensemble retriever that combines multiple retrievers.
    
    Uses Reciprocal Rank Fusion (RRF) to combine results
    from dense and sparse retrievers.
    """
    
    retrievers: List[BaseRetriever] = Field(default_factory=list)
    weights: List[float] = Field(default_factory=list)
    c: int = Field(default=60)  # RRF constant
    
    class Config:
        arbitrary_types_allowed = True
    
    @classmethod
    def from_retrievers(
        cls,
        retrievers: List[BaseRetriever],
        weights: Optional[List[float]] = None,
        c: int = 60
    ) -> "EnsembleRetriever":
        """
        Create an ensemble from multiple retrievers.
        
        Args:
            retrievers: List of retrievers to combine
            weights: Optional weights for each retriever
            c: RRF constant (default 60)
            
        Returns:
            Configured EnsembleRetriever
        """
        if weights is None:
            weights = [1.0 / len(retrievers)] * len(retrievers)
        
        if len(weights) != len(retrievers):
            raise ValueError("Number of weights must match number of retrievers")
        
        return cls(retrievers=retrievers, weights=weights, c=c)
    
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        """Retrieve and fuse documents from all retrievers."""
        # Get results from each retriever
        all_results = []
        for retriever in self.retrievers:
            try:
                results = retriever.invoke(query)
                all_results.append(results)
            except Exception as e:
                logger.warning(f"Retriever failed: {e}")
                all_results.append([])
        
        # Apply Reciprocal Rank Fusion
        fused_docs = self._reciprocal_rank_fusion(all_results)
        
        return fused_docs
    
    def _reciprocal_rank_fusion(
        self,
        all_results: List[List[Document]]
    ) -> List[Document]:
        """
        Combine results using Reciprocal Rank Fusion.
        
        RRF score = sum(weight / (c + rank)) for each retriever
        """
        # Map document content to scores and docs
        doc_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}
        
        for retriever_idx, results in enumerate(all_results):
            weight = self.weights[retriever_idx]
            
            for rank, doc in enumerate(results):
                # Use content hash as key for deduplication
                doc_key = hash(doc.page_content)
                
                # Calculate RRF score
                rrf_score = weight / (self.c + rank + 1)
                
                if doc_key in doc_scores:
                    doc_scores[doc_key] += rrf_score
                else:
                    doc_scores[doc_key] = rrf_score
                    doc_map[doc_key] = doc
        
        # Sort by combined score
        sorted_docs = sorted(
            doc_map.keys(),
            key=lambda k: doc_scores[k],
            reverse=True
        )
        
        # Return documents with fusion scores
        results = []
        for doc_key in sorted_docs:
            doc = doc_map[doc_key].copy()
            doc.metadata["rrf_score"] = doc_scores[doc_key]
            results.append(doc)
        
        return results


# ============== Re-Ranker ==============

class LLMReranker:
    """
    LLM-based re-ranker using Ollama or Groq.
    
    Re-ranks retrieved documents based on relevance
    to the query using an LLM for scoring.
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        self._llm = None
    
    @property
    def llm(self):
        """Lazy load LLM."""
        if self._llm is None:
            if self.config.llm_provider == "ollama":
                self._llm = self._get_ollama_llm()
            else:
                self._llm = self._get_groq_llm()
        return self._llm
    
    def _get_ollama_llm(self):
        """Get Ollama LLM for re-ranking."""
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ImportError("Install langchain-ollama: pip install langchain-ollama")
        
        return ChatOllama(
            model=self.config.ollama_llm_model,
            base_url=self.config.ollama_base_url,
            temperature=0
        )
    
    def _get_groq_llm(self):
        """Get Groq LLM for re-ranking."""
        try:
            from langchain_groq import ChatGroq
        except ImportError:
            raise ImportError("Install langchain-groq: pip install langchain-groq")
        
        if not self.config.groq_api_key:
            raise ValueError("Groq API key required. Set RAG_GROQ_API_KEY environment variable.")
        
        return ChatGroq(
            model=self.config.groq_model,
            api_key=self.config.groq_api_key,
            temperature=0
        )
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Document]:
        """
        Re-rank documents based on relevance to query.
        
        Args:
            query: The search query
            documents: Documents to re-rank
            top_k: Number of documents to return
            
        Returns:
            Re-ranked list of documents
        """
        if not documents:
            return []
        
        if len(documents) <= top_k:
            return documents
        
        # Score each document
        scored_docs = []
        
        for doc in documents:
            try:
                score = self._score_document(query, doc)
                scored_docs.append((doc, score))
            except Exception as e:
                logger.warning(f"Failed to score document: {e}")
                scored_docs.append((doc, 0.0))
        
        # Sort by score descending
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k with scores in metadata
        results = []
        for doc, score in scored_docs[:top_k]:
            doc_copy = doc.copy()
            doc_copy.metadata["rerank_score"] = score
            results.append(doc_copy)
        
        logger.info(f"Re-ranked {len(documents)} docs to top {len(results)}")
        return results
    
    def _score_document(self, query: str, document: Document) -> float:
        """
        Score a document's relevance to the query.
        
        Uses LLM to assess relevance on a 0-10 scale.
        """
        prompt = f"""Rate the relevance of the following document to the query on a scale of 0-10.
Only respond with a single number.

Query: {query}

Document: {document.page_content[:1000]}

Relevance score (0-10):"""
        
        try:
            response = self.llm.invoke(prompt)
            score_text = response.content.strip()
            
            # Extract number from response
            import re
            numbers = re.findall(r'\d+(?:\.\d+)?', score_text)
            if numbers:
                score = float(numbers[0])
                return min(max(score, 0), 10) / 10  # Normalize to 0-1
            return 0.5
            
        except Exception as e:
            logger.warning(f"Scoring failed: {e}")
            return 0.5


# ============== Cross-Encoder Reranker (Alternative) ==============

class CrossEncoderReranker:
    """
    Cross-encoder based re-ranker using sentence-transformers.
    
    Faster than LLM re-ranking and often more accurate.
    Uses models like 'cross-encoder/ms-marco-MiniLM-L-6-v2'.
    """
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        """Lazy load cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                raise ImportError(
                    "Install sentence-transformers: pip install sentence-transformers"
                )
            
            self._model = CrossEncoder(self.model_name)
        return self._model
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Document]:
        """
        Re-rank documents using cross-encoder.
        
        Args:
            query: The search query
            documents: Documents to re-rank
            top_k: Number of documents to return
            
        Returns:
            Re-ranked list of documents
        """
        if not documents:
            return []
        
        if len(documents) <= top_k:
            return documents
        
        # Create query-document pairs
        pairs = [(query, doc.page_content) for doc in documents]
        
        # Get scores from cross-encoder
        scores = self.model.predict(pairs)
        
        # Combine with documents and sort
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k with scores
        results = []
        for doc, score in scored_docs[:top_k]:
            doc_copy = doc.copy()
            doc_copy.metadata["rerank_score"] = float(score)
            results.append(doc_copy)
        
        logger.info(f"Re-ranked {len(documents)} docs to top {len(results)}")
        return results


# ============== Hybrid Retriever ==============

class HybridRetriever:
    """
    Main hybrid retriever combining dense and sparse retrieval with re-ranking.
    
    Pipeline:
    1. Dense retrieval (vector similarity via Chroma)
    2. Sparse retrieval (BM25 keyword matching)
    3. Reciprocal Rank Fusion (combine results)
    4. Re-ranking (LLM or cross-encoder)
    
    Usage:
        retriever = HybridRetriever()
        
        # Add documents
        retriever.add_documents(documents)
        
        # Retrieve
        results = retriever.retrieve("How to reset password?")
        
        # Get as LangChain retriever
        lc_retriever = retriever.as_retriever()
    """
    
    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        use_cross_encoder: bool = False
    ):
        self.config = config or get_config()
        self.use_cross_encoder = use_cross_encoder
        
        # Initialize components
        self.vector_store = VectorStoreManager(config)
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.ensemble_retriever: Optional[EnsembleRetriever] = None
        
        # Initialize re-ranker
        if self.config.enable_reranking:
            if use_cross_encoder:
                self.reranker = CrossEncoderReranker()
            else:
                self.reranker = LLMReranker(config)
        else:
            self.reranker = None
        
        # Track documents for BM25
        self._documents: List[Document] = []
    
    def add_documents(self, documents: List[Document]) -> int:
        """
        Add documents to both dense and sparse indices.
        
        Args:
            documents: List of LangChain Document objects
            
        Returns:
            Number of documents added
        """
        if not documents:
            return 0
        
        # Add to vector store (dense)
        self.vector_store.add_documents(documents)
        
        # Track for BM25 (sparse)
        self._documents.extend(documents)
        
        # Rebuild BM25 index
        self._rebuild_bm25()
        
        # Rebuild ensemble
        self._rebuild_ensemble()
        
        logger.info(f"Added {len(documents)} documents to hybrid retriever")
        return len(documents)
    
    def _rebuild_bm25(self):
        """Rebuild the BM25 index with all documents."""
        if self._documents:
            self.bm25_retriever = BM25Retriever.from_documents(
                documents=self._documents,
                k=self.config.top_k_retrieval
            )
    
    def _rebuild_ensemble(self):
        """Rebuild the ensemble retriever."""
        retrievers = []
        weights = []
        
        # Add dense retriever
        dense_retriever = self.vector_store.get_retriever(
            search_kwargs={"k": self.config.top_k_retrieval}
        )
        retrievers.append(dense_retriever)
        weights.append(self.config.dense_weight)
        
        # Add sparse retriever if available
        if self.bm25_retriever:
            retrievers.append(self.bm25_retriever)
            weights.append(self.config.sparse_weight)
        
        if retrievers:
            self.ensemble_retriever = EnsembleRetriever.from_retrievers(
                retrievers=retrievers,
                weights=weights
            )
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank: Optional[bool] = None
    ) -> List[Document]:
        """
        Retrieve documents using hybrid search.
        
        Args:
            query: Search query
            top_k: Number of results (uses config default if None)
            rerank: Whether to apply re-ranking (uses config if None)
            
        Returns:
            List of relevant documents
        """
        top_k = top_k or self.config.top_k_rerank
        should_rerank = rerank if rerank is not None else self.config.enable_reranking
        
        # Get initial results from ensemble
        if self.ensemble_retriever:
            results = self.ensemble_retriever.invoke(query)
        else:
            # Fall back to vector store only
            results = self.vector_store.similarity_search(
                query,
                k=self.config.top_k_retrieval
            )
        
        # Apply re-ranking
        if should_rerank and self.reranker and len(results) > top_k:
            results = self.reranker.rerank(query, results, top_k=top_k)
        else:
            results = results[:top_k]
        
        logger.info(f"Retrieved {len(results)} documents for query: {query[:50]}...")
        return results
    
    def retrieve_with_scores(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve documents with relevance scores.
        
        Returns (document, score) tuples sorted by score.
        """
        documents = self.retrieve(query, top_k=top_k)
        
        results = []
        for doc in documents:
            # Get best available score
            score = doc.metadata.get(
                "rerank_score",
                doc.metadata.get(
                    "rrf_score",
                    doc.metadata.get("bm25_score", 0.5)
                )
            )
            results.append((doc, score))
        
        return results
    
    def as_retriever(self) -> BaseRetriever:
        """
        Get as a LangChain retriever for chain integration.
        
        Note: This returns the ensemble retriever without re-ranking.
        For re-ranking, use the retrieve() method directly.
        """
        if self.ensemble_retriever:
            return self.ensemble_retriever
        return self.vector_store.get_retriever()
    
    def get_stats(self) -> Dict:
        """Get retriever statistics."""
        return {
            "total_documents": len(self._documents),
            "dense_weight": self.config.dense_weight,
            "sparse_weight": self.config.sparse_weight,
            "reranking_enabled": self.config.enable_reranking,
            "reranker_type": "cross_encoder" if self.use_cross_encoder else "llm",
            **self.vector_store.get_stats()
        }
    
    def clear(self):
        """Clear all documents and reset retriever."""
        self._documents.clear()
        self.bm25_retriever = None
        self.ensemble_retriever = None
        self.vector_store.reset()
        logger.info("Hybrid retriever cleared")


# ============== Retriever with LangChain's Built-in Ensemble ==============

def create_langchain_ensemble_retriever(
    vectorstore,
    documents: List[Document],
    config: Optional[RAGConfig] = None
) -> BaseRetriever:
    """
    Create an ensemble retriever using LangChain's built-in EnsembleRetriever.
    
    This is an alternative that uses LangChain's official implementation.
    """
    config = config or get_config()
    
    try:
        from langchain.retrievers import EnsembleRetriever as LCEnsembleRetriever
        from langchain_community.retrievers import BM25Retriever as LCBm25Retriever
    except ImportError:
        raise ImportError(
            "Install langchain and rank-bm25: "
            "pip install langchain rank-bm25"
        )
    
    # Create vector retriever
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": config.top_k_retrieval}
    )
    
    # Create BM25 retriever
    bm25_retriever = LCBm25Retriever.from_documents(
        documents,
        k=config.top_k_retrieval
    )
    
    # Create ensemble
    ensemble = LCEnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[config.dense_weight, config.sparse_weight]
    )
    
    return ensemble


# ============== Context Compressor (Optional Enhancement) ==============

class ContextCompressor:
    """
    Compresses retrieved context to fit LLM context windows.
    
    Uses LLM to extract only the most relevant parts of documents.
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        self._llm = None
    
    @property
    def llm(self):
        """Lazy load LLM."""
        if self._llm is None:
            if self.config.llm_provider == "ollama":
                from langchain_ollama import ChatOllama
                self._llm = ChatOllama(
                    model=self.config.ollama_llm_model,
                    base_url=self.config.ollama_base_url,
                    temperature=0
                )
            else:
                from langchain_groq import ChatGroq
                self._llm = ChatGroq(
                    model=self.config.groq_model,
                    api_key=self.config.groq_api_key,
                    temperature=0
                )
        return self._llm
    
    def compress(
        self,
        query: str,
        documents: List[Document],
        max_tokens: int = 2000
    ) -> str:
        """
        Compress documents into a concise context.
        
        Args:
            query: The user's query
            documents: Retrieved documents
            max_tokens: Maximum context length
            
        Returns:
            Compressed context string
        """
        # Combine document content
        combined = "\n\n---\n\n".join([
            doc.page_content for doc in documents
        ])
        
        # If already short enough, return as-is
        if len(combined.split()) < max_tokens:
            return combined
        
        # Use LLM to compress
        prompt = f"""Extract only the information relevant to answering this question.
Be concise but include all relevant details.

Question: {query}

Documents:
{combined[:8000]}

Relevant information:"""
        
        try:
            response = self.llm.invoke(prompt)
            return response.content
        except Exception as e:
            logger.warning(f"Compression failed: {e}")
            # Fall back to truncation
            return combined[:max_tokens * 4]  # Rough char estimation


# ============== Convenience Functions ==============

def create_hybrid_retriever(
    documents: List[Document],
    config: Optional[RAGConfig] = None
) -> HybridRetriever:
    """
    Convenience function to create and populate a hybrid retriever.
    """
    retriever = HybridRetriever(config)
    retriever.add_documents(documents)
    return retriever


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create test documents
    docs = [
        Document(
            page_content="To reset your password, go to Settings > Security > Reset Password.",
            metadata={"source": "faq", "topic": "password"}
        ),
        Document(
            page_content="Contact support at support@example.com for account issues.",
            metadata={"source": "contact", "topic": "support"}
        ),
        Document(
            page_content="Our business hours are 9 AM to 5 PM EST, Monday through Friday.",
            metadata={"source": "hours", "topic": "general"}
        ),
    ]
    
    # Create retriever
    retriever = HybridRetriever()
    retriever.add_documents(docs)
    
    # Search
    results = retriever.retrieve("How do I reset my password?", top_k=2)
    
    for doc in results:
        print(f"Score: {doc.metadata.get('rrf_score', 'N/A')}")
        print(f"Content: {doc.page_content[:100]}...")
        print("---")
