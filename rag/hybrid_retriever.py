import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field
from .config import RAGConfig, get_config
from .embedding_generator import VectorStoreManager, get_embedding_provider

logger = logging.getLogger(__name__)


# RE-RANKER
class LLMReranker:

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        self._llm = None
    
    @property
    def llm(self):
        if self._llm is None:
            if self.config.llm_provider == "ollama":
                self._llm = self._get_ollama_llm()
            else:
                self._llm = self._get_groq_llm()
        return self._llm
    
    def _get_ollama_llm(self):
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ImportError("Install langchain-ollama: pip install langchain-ollama")
        
        return ChatOllama(model=self.config.ollama_llm_model,base_url=self.config.ollama_base_url,temperature=0)
    
    def _get_groq_llm(self):
        try:
            from langchain_groq import ChatGroq
        except ImportError:
            raise ImportError("Install langchain-groq: pip install langchain-groq")
        
        if not self.config.groq_api_key:
            raise ValueError("Groq API key required. Set RAG_GROQ_API_KEY environment variable.")
        
        return ChatGroq(model=self.config.groq_model,api_key=self.config.groq_api_key,temperature=0)
    
    def rerank(self,query: str,documents: List[Document],top_k: int = 5) -> List[Document]:
        
        if not documents:
            return []
        
        if len(documents) <= top_k:
            return documents
        
        scored_docs = []
        
        for doc in documents:
            try:
                score = self._score_document(query, doc)
                scored_docs.append((doc, score))
            except Exception as e:
                logger.warning(f"Failed to score document: {e}")
                scored_docs.append((doc, 0.0))
        
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for doc, score in scored_docs[:top_k]:
            doc_copy = doc.copy()
            doc_copy.metadata["rerank_score"] = score
            results.append(doc_copy)
        
        logger.info(f"Re-ranked {len(documents)} docs to top {len(results)}")
        return results
    
    def _score_document(self, query: str, document: Document) -> float:
        prompt = f"""Rate the relevance of the following document to the query on a scale of 0-10.
Only respond with a single number.

Query: {query}

Document: {document.page_content[:1000]}

Relevance score (0-10):"""
        
        try:
            response = self.llm.invoke(prompt)
            score_text = response.content.strip()
            
            import re
            numbers = re.findall(r'\d+(?:\.\d+)?', score_text)
            if numbers:
                score = float(numbers[0])
                return min(max(score, 0), 10) / 10 
            return 0.5
            
        except Exception as e:
            logger.warning(f"Scoring failed: {e}")
            return 0.5

#HYBRID RETRIEVER
class HybridRetriever:
    
    def __init__(self,config: Optional[RAGConfig] = None):
        self.config = config or get_config()
        self.vector_store = VectorStoreManager(config)
        self.ensemble_retriever = None
        
        if self.config.enable_reranking:
            self.reranker = LLMReranker(config)
        else:
            self.reranker = None
        
        self._documents: List[Document] = []
    
    def add_documents(self, documents: List[Document]) -> int:
        if not documents:
            return 0
        
        self.vector_store.add_documents(documents)
        self._documents.extend(documents)
        self._rebuild_ensemble()
        
        logger.info(f"Added {len(documents)} documents to hybrid retriever")
        return len(documents)
    
    def _rebuild_ensemble(self):
        try:
            from langchain.retrievers import EnsembleRetriever as LCEnsembleRetriever
            from langchain_community.retrievers import BM25Retriever as LCBm25Retriever
        except ImportError:
            raise ImportError("Install langchain and rank-bm25: pip install langchain rank-bm25")

        if not self._documents:
            return

        dense_retriever = self.vector_store.get_retriever(
            search_kwargs={"k": self.config.top_k_retrieval}
        )
        
        bm25_retriever = LCBm25Retriever.from_documents(
            self._documents,
            k=self.config.top_k_retrieval
        )
        
        self.ensemble_retriever = LCEnsembleRetriever(
            retrievers=[dense_retriever, bm25_retriever],
            weights=[self.config.dense_weight, self.config.sparse_weight]
        )
    
    def retrieve(self,query: str,top_k: Optional[int] = None,rerank: Optional[bool] = None) -> List[Document]:
    
        top_k = top_k or self.config.top_k_rerank
        should_rerank = rerank if rerank is not None else self.config.enable_reranking
        
        if self.ensemble_retriever:
            results = self.ensemble_retriever.invoke(query)
        else:
            results = self.vector_store.similarity_search(
                query,
                k=self.config.top_k_retrieval
            )
        if should_rerank and self.reranker and len(results) > top_k:
            results = self.reranker.rerank(query, results, top_k=top_k)
        else:
            results = results[:top_k]
        
        logger.info(f"Retrieved {len(results)} documents for query: {query[:50]}...")
        return results
    
    def retrieve_with_scores(self,query: str,top_k: Optional[int] = None) -> List[Tuple[Document, float]]:
       
        documents = self.retrieve(query, top_k=top_k)
        
        results = []
        for doc in documents:
            score = doc.metadata.get(
                "rerank_score",
                doc.metadata.get(
                    "rrf_score",
                    doc.metadata.get("bm25_score", 0.5)
                )
            )
            results.append((doc, score))
        
        return results

