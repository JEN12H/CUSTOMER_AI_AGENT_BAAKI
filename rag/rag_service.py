import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from .config import RAGConfig, get_config
from .data_ingestion import DataIngestionPipeline, IngestionResult
from .embedding_generator import EmbeddingGenerator, SemanticChunker
from .hybrid_retriever import HybridRetriever
logger = logging.getLogger(__name__)

#DATA MODELS
@dataclass
class RAGResponse:
    """Response from the RAG system."""
    answer: str
    sources: List[Dict] = field(default_factory=list)
    context: str = ""
    query: str = ""
    metadata: Dict = field(default_factory=dict)

@dataclass 
class RAGStats:
    """Statistics about the RAG system."""
    total_documents: int = 0
    total_chunks: int = 0
    embedding_model: str = ""
    llm_model: str = ""
    retrieval_method: str = "hybrid"

#RAG SERVICE
class RAGService:
    "MAIN RAG SERVICE FOR CUSTOMER SUPPORT"
    DEFAULT_SYSTEM_PROMPT = """You are a helpful customer support assistant.
Use the following context to answer the customer's question accurately and helpfully.
If you don't know the answer based on the context, say so honestly.
Always be polite, professional, and concise.

Context:
{context}

Previous conversation (if any):
{chat_history}"""
    
    def __init__(self,config: Optional[RAGConfig] = None,system_prompt: Optional[str] = None):
        self.config = config or get_config()
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        
        # Initialize components
        self.ingestion = DataIngestionPipeline(config)
        self.embedding_generator = EmbeddingGenerator(config)
        self.retriever = HybridRetriever(config)
        self.chunker = SemanticChunker(config)
        self._llm = None
        self.chat_history: List[Dict] = []
    #LLM Setup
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
        
        return ChatOllama(model=self.config.ollama_llm_model,base_url=self.config.ollama_base_url,temperature=0.7)
    
    def _get_groq_llm(self):
        try:
            from langchain_groq import ChatGroq
        except ImportError:
            raise ImportError("Install langchain-groq: pip install langchain-groq")
        
        if not self.config.groq_api_key:
            raise ValueError("Groq API key required. Set RAG_GROQ_API_KEY.")
        
        return ChatGroq( model=self.config.groq_model,api_key=self.config.groq_api_key,temperature=0.7)
    
    #Ingestion Methods
    def ingest_pdf(self, path: str) -> IngestionResult:
        result = self.ingestion.ingest(path)
        
        if result.success and result.documents:
            self._process_documents(result.documents)
        return result
    
    def ingest_url(self, url: str) -> IngestionResult:
        result = self.ingestion.ingest(url)
        
        if result.success and result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_urls(self, urls: List[str]) -> IngestionResult:
        result = self.ingestion.ingest_batch(urls)
        
        if result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_document(self, path: str) -> IngestionResult:
        result = self.ingestion.ingest(path)
        
        if result.success and result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_directory(self,directory: str,recursive: bool = True) -> IngestionResult:
        result = self.ingestion.ingest_directory(directory, recursive=recursive)
        
        if result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_text(self,text: str,metadata: Optional[Dict] = None) -> IngestionResult:
        doc = Document(page_content=text,metadata=metadata or {"source": "direct_input", "type": "text"})
        self._process_documents([doc])
        return IngestionResult(success=True,documents=[doc],stats={"documents_ingested": 1, "total_characters": len(text)})
    
    def _process_documents(self, documents: List[Document]):
        chunks = self.chunker.chunk_documents(documents, method="recursive")
        
        self.retriever.add_documents(chunks)
        
        logger.info(f"Processed {len(documents)} docs into {len(chunks)} chunks")
    
    #Query Methods
    def query(self,question: str,top_k: Optional[int] = None,include_sources: bool = True,chat_history: Optional[List[Dict]] = None) -> RAGResponse:
        top_k = top_k or self.config.top_k_rerank
        history = chat_history or self.chat_history
        documents = self.retriever.retrieve(question, top_k=top_k)
        
        if not documents:
            return RAGResponse(
                answer="I don't have enough information to answer that question. "
                       "Please make sure the knowledge base has been populated with relevant content.",
                sources=[],
                context="",
                query=question
            )
        context = self._build_context(documents)
        history_text = self._format_chat_history(history)
        answer = self._generate_answer(question, context, history_text)

        sources = []
        if include_sources:
            for doc in documents:
                source_info = {
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "score": doc.metadata.get("rerank_score", doc.metadata.get("rrf_score", 0))
                }
                sources.append(source_info)
        
        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": answer})
        
        return RAGResponse(answer=answer,sources=sources,context=context,query=question,
            metadata={
                "documents_retrieved": len(documents),
                "model": self.config.ollama_llm_model if self.config.llm_provider == "ollama" else self.config.groq_model
            }
        )
    
    def query_text(self, question: str) -> str:
        response = self.query(question)
        return response.answer
    
    def retrieve_only(self,question: str,top_k: Optional[int] = None) -> List[Document]:
        top_k = top_k or self.config.top_k_rerank
        return self.retriever.retrieve(question, top_k=top_k)
    
    def _build_context(self, documents: List[Document]) -> str:
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            context_parts.append(f"[{i}] {doc.page_content}")
    
        return "\n\n".join(context_parts)
    
    def _format_chat_history(self, history: List[Dict]) -> str:
        if not history:
            return "No previous conversation."
        
        recent = history[-6:]
        
        formatted = []
        for msg in recent:
            role = msg.get("role", "user").capitalize()
            content = msg.get("content", "")
            formatted.append(f"{role}: {content}")
        
        return "\n".join(formatted)
    
    def _generate_answer(self,question: str,context: str,chat_history: str) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human", "{question}")
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        
        try:
            answer = chain.invoke({
                "context": context,
                "chat_history": chat_history,
                "question": question
            })
            return answer
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            return f"I encountered an error while generating a response: {str(e)}"
    
    #Chain Methods
    def get_rag_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human", "{question}")
        ])
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        chain = (
            {
                "context": self.retriever.as_retriever() | format_docs,
                "chat_history": lambda _: "",
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    def get_retriever(self):
        return self.retriever.as_retriever()
    
    # Utility Methods
    def get_stats(self) -> Dict:
        return {
            "ingestion": self.ingestion.ingested_docs.__len__(),
            "retriever": self.retriever.get_stats(),
            "embedding_generator": self.embedding_generator.get_stats(),
            "llm_provider": self.config.llm_provider,
            "llm_model": self.config.ollama_llm_model if self.config.llm_provider == "ollama" else self.config.groq_model
        }
    
    def clear_chat_history(self):
        self.chat_history.clear()
        logger.info("Chat history cleared")
    
    def clear_knowledge_base(self):
        self.ingestion.clear()
        self.retriever.clear()
        self.chat_history.clear()
        logger.warning("Knowledge base cleared")

#Tool Factory
def create_rag_tool(service: Optional[RAGService] = None):
    try:
        from langchain.tools import Tool
    except ImportError:
        raise ImportError("Install langchain: pip install langchain")
    
    if service is None:
        service = RAGService()
    
    return Tool(
        name="customer_support_knowledge_base",
        description=(
            "Search the customer support knowledge base for information. "
            "Use this tool to answer questions about products, services, "
            "policies, troubleshooting, and frequently asked questions. "
            "Input should be the customer's question."
        ),
        func=service.query_text
    )

def create_rag_tools(service: Optional[RAGService] = None) -> List:
    try:
        from langchain.tools import Tool, StructuredTool
        from pydantic import BaseModel, Field
    except ImportError:
        raise ImportError("Install langchain: pip install langchain")
    
    if service is None:
        service = RAGService()
    
    # Query tool
    query_tool = Tool(
        name="search_knowledge_base",
        description="Search the customer support knowledge base to find relevant information.",
        func=service.query_text
    )
    
    class IngestURLInput(BaseModel):
        url: str = Field(description="The URL to ingest into the knowledge base")
    
    def ingest_url_func(url: str) -> str:
        result = service.ingest_url(url)
        if result.success:
            return f"Successfully ingested content from {url}"
        return f"Failed to ingest: {result.errors}"
    
    ingest_tool = StructuredTool.from_function(
        func=ingest_url_func,
        name="add_url_to_knowledge_base",
        description="Add content from a URL to the knowledge base",
        args_schema=IngestURLInput
    )
    
    return [query_tool, ingest_tool]



