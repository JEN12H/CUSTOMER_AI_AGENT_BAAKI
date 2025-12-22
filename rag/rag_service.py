"""
RAG Service Module - Main Entry Point.

This module provides the unified RAG service that can be used as:
1. A callable tool/function for agents
2. A standalone REST API service

Integrates all components:
- Data ingestion (PDF, Web, Documents)
- Embedding generation with semantic chunking
- Hybrid retrieval with re-ranking
- Answer generation using Ollama/Groq LLMs
"""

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

# Configure logging
logger = logging.getLogger(__name__)


# ============== Data Models ==============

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


# ============== RAG Service ==============

class RAGService:
    """
    Main RAG Service for Customer Support.
    
    This is the primary interface for the RAG system, providing:
    - Document ingestion from multiple sources
    - Intelligent retrieval with hybrid search
    - Answer generation with source citations
    
    Usage as a Tool:
        service = RAGService()
        
        # Ingest knowledge base
        service.ingest_pdf("path/to/manual.pdf")
        service.ingest_url("https://docs.example.com")
        
        # Query
        response = service.query("How do I reset my password?")
        print(response.answer)
        print(response.sources)
    
    Usage as a LangChain Tool:
        from langchain.tools import Tool
        
        service = RAGService()
        
        rag_tool = Tool(
            name="knowledge_base",
            description="Search the customer support knowledge base",
            func=service.query_text
        )
    """
    
    # Default system prompt for customer support
    DEFAULT_SYSTEM_PROMPT = """You are a helpful customer support assistant.
Use the following context to answer the customer's question accurately and helpfully.
If you don't know the answer based on the context, say so honestly.
Always be polite, professional, and concise.

Context:
{context}

Previous conversation (if any):
{chat_history}"""
    
    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        system_prompt: Optional[str] = None
    ):
        self.config = config or get_config()
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        
        # Initialize components
        self.ingestion = DataIngestionPipeline(config)
        self.embedding_generator = EmbeddingGenerator(config)
        self.retriever = HybridRetriever(config)
        self.chunker = SemanticChunker(config)
        
        # LLM for answer generation
        self._llm = None
        
        # Chat history for context
        self.chat_history: List[Dict] = []
    
    # ============== LLM Setup ==============
    
    @property
    def llm(self):
        """Lazy load the LLM."""
        if self._llm is None:
            if self.config.llm_provider == "ollama":
                self._llm = self._get_ollama_llm()
            else:
                self._llm = self._get_groq_llm()
        return self._llm
    
    def _get_ollama_llm(self):
        """Get Ollama LLM."""
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ImportError("Install langchain-ollama: pip install langchain-ollama")
        
        return ChatOllama(
            model=self.config.ollama_llm_model,
            base_url=self.config.ollama_base_url,
            temperature=0.7
        )
    
    def _get_groq_llm(self):
        """Get Groq LLM."""
        try:
            from langchain_groq import ChatGroq
        except ImportError:
            raise ImportError("Install langchain-groq: pip install langchain-groq")
        
        if not self.config.groq_api_key:
            raise ValueError("Groq API key required. Set RAG_GROQ_API_KEY.")
        
        return ChatGroq(
            model=self.config.groq_model,
            api_key=self.config.groq_api_key,
            temperature=0.7
        )
    
    # ============== Ingestion Methods ==============
    
    def ingest_pdf(self, path: str) -> IngestionResult:
        """
        Ingest a PDF file into the knowledge base.
        
        Args:
            path: Path to PDF file
            
        Returns:
            IngestionResult with status and stats
        """
        result = self.ingestion.ingest(path)
        
        if result.success and result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_url(self, url: str) -> IngestionResult:
        """
        Ingest content from a web URL.
        
        Args:
            url: URL to scrape
            
        Returns:
            IngestionResult with status and stats
        """
        result = self.ingestion.ingest(url)
        
        if result.success and result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_urls(self, urls: List[str]) -> IngestionResult:
        """
        Ingest content from multiple URLs.
        
        Args:
            urls: List of URLs to scrape
            
        Returns:
            Combined IngestionResult
        """
        result = self.ingestion.ingest_batch(urls)
        
        if result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_document(self, path: str) -> IngestionResult:
        """
        Ingest a document file (txt, docx, md, etc.).
        
        Args:
            path: Path to document
            
        Returns:
            IngestionResult with status and stats
        """
        result = self.ingestion.ingest(path)
        
        if result.success and result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_directory(
        self,
        directory: str,
        recursive: bool = True
    ) -> IngestionResult:
        """
        Ingest all supported files from a directory.
        
        Args:
            directory: Path to directory
            recursive: Whether to search subdirectories
            
        Returns:
            IngestionResult with status and stats
        """
        result = self.ingestion.ingest_directory(directory, recursive=recursive)
        
        if result.documents:
            self._process_documents(result.documents)
        
        return result
    
    def ingest_text(
        self,
        text: str,
        metadata: Optional[Dict] = None
    ) -> IngestionResult:
        """
        Ingest raw text directly.
        
        Args:
            text: Text content to ingest
            metadata: Optional metadata
            
        Returns:
            IngestionResult
        """
        doc = Document(
            page_content=text,
            metadata=metadata or {"source": "direct_input", "type": "text"}
        )
        
        self._process_documents([doc])
        
        return IngestionResult(
            success=True,
            documents=[doc],
            stats={"documents_ingested": 1, "total_characters": len(text)}
        )
    
    def _process_documents(self, documents: List[Document]):
        """Process documents: chunk, embed, and index."""
        # Chunk documents
        chunks = self.chunker.chunk_documents(documents, method="recursive")
        
        # Add to retriever (handles embedding and indexing)
        self.retriever.add_documents(chunks)
        
        logger.info(f"Processed {len(documents)} docs into {len(chunks)} chunks")
    
    # ============== Query Methods ==============
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        include_sources: bool = True,
        chat_history: Optional[List[Dict]] = None
    ) -> RAGResponse:
        """
        Query the knowledge base and generate an answer.
        
        Args:
            question: The user's question
            top_k: Number of documents to retrieve
            include_sources: Whether to include source citations
            chat_history: Optional conversation history
            
        Returns:
            RAGResponse with answer and sources
        """
        top_k = top_k or self.config.top_k_rerank
        history = chat_history or self.chat_history
        
        # Retrieve relevant documents
        documents = self.retriever.retrieve(question, top_k=top_k)
        
        if not documents:
            return RAGResponse(
                answer="I don't have enough information to answer that question. "
                       "Please make sure the knowledge base has been populated with relevant content.",
                sources=[],
                context="",
                query=question
            )
        
        # Build context from documents
        context = self._build_context(documents)
        
        # Format chat history
        history_text = self._format_chat_history(history)
        
        # Generate answer
        answer = self._generate_answer(question, context, history_text)
        
        # Extract sources
        sources = []
        if include_sources:
            for doc in documents:
                source_info = {
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "score": doc.metadata.get("rerank_score", doc.metadata.get("rrf_score", 0))
                }
                sources.append(source_info)
        
        # Update chat history
        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": answer})
        
        return RAGResponse(
            answer=answer,
            sources=sources,
            context=context,
            query=question,
            metadata={
                "documents_retrieved": len(documents),
                "model": self.config.ollama_llm_model if self.config.llm_provider == "ollama" else self.config.groq_model
            }
        )
    
    def query_text(self, question: str) -> str:
        """
        Simple text query - returns just the answer string.
        
        Useful for LangChain tool integration.
        
        Args:
            question: The user's question
            
        Returns:
            Answer string
        """
        response = self.query(question)
        return response.answer
    
    def retrieve_only(
        self,
        question: str,
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        Retrieve documents without generating an answer.
        
        Useful when you want to use your own LLM or processing.
        
        Args:
            question: The search query
            top_k: Number of documents to retrieve
            
        Returns:
            List of relevant documents
        """
        top_k = top_k or self.config.top_k_rerank
        return self.retriever.retrieve(question, top_k=top_k)
    
    def _build_context(self, documents: List[Document]) -> str:
        """Build context string from retrieved documents."""
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            context_parts.append(f"[{i}] {doc.page_content}")
        
        return "\n\n".join(context_parts)
    
    def _format_chat_history(self, history: List[Dict]) -> str:
        """Format chat history for the prompt."""
        if not history:
            return "No previous conversation."
        
        # Only include last few exchanges
        recent = history[-6:]  # Last 3 exchanges
        
        formatted = []
        for msg in recent:
            role = msg.get("role", "user").capitalize()
            content = msg.get("content", "")
            formatted.append(f"{role}: {content}")
        
        return "\n".join(formatted)
    
    def _generate_answer(
        self,
        question: str,
        context: str,
        chat_history: str
    ) -> str:
        """Generate an answer using the LLM."""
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
    
    # ============== Chain Methods ==============
    
    def get_rag_chain(self):
        """
        Get a LangChain RAG chain for integration.
        
        Returns a chain that can be used in LangChain pipelines.
        """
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
        """Get the underlying retriever for custom chains."""
        return self.retriever.as_retriever()
    
    # ============== Utility Methods ==============
    
    def get_stats(self) -> Dict:
        """Get RAG system statistics."""
        return {
            "ingestion": self.ingestion.ingested_docs.__len__(),
            "retriever": self.retriever.get_stats(),
            "embedding_generator": self.embedding_generator.get_stats(),
            "llm_provider": self.config.llm_provider,
            "llm_model": self.config.ollama_llm_model if self.config.llm_provider == "ollama" else self.config.groq_model
        }
    
    def clear_chat_history(self):
        """Clear the chat history."""
        self.chat_history.clear()
        logger.info("Chat history cleared")
    
    def clear_knowledge_base(self):
        """Clear all ingested documents and reset the system."""
        self.ingestion.clear()
        self.retriever.clear()
        self.chat_history.clear()
        logger.warning("Knowledge base cleared")


# ============== Tool Factory ==============

def create_rag_tool(service: Optional[RAGService] = None):
    """
    Create a LangChain Tool from the RAG service.
    
    Usage:
        tool = create_rag_tool()
        
        # In an agent
        tools = [tool]
        agent = initialize_agent(tools, llm, ...)
    """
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
    """
    Create multiple LangChain Tools for RAG operations.
    
    Returns tools for:
    - Querying the knowledge base
    - Adding new content
    """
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
    
    # Ingest URL tool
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


# ============== FastAPI Service (Optional) ==============

def create_api_app(service: Optional[RAGService] = None):
    """
    Create a FastAPI app for the RAG service.
    
    Usage:
        app = create_api_app()
        uvicorn.run(app, host="0.0.0.0", port=8000)
    """
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError:
        raise ImportError("Install fastapi: pip install fastapi uvicorn")
    
    if service is None:
        service = RAGService()
    
    app = FastAPI(
        title="RAG Customer Support API",
        description="Retrieval-Augmented Generation API for Customer Support",
        version="1.0.0"
    )
    
    class QueryRequest(BaseModel):
        question: str
        top_k: Optional[int] = None
    
    class QueryResponse(BaseModel):
        answer: str
        sources: List[Dict]
        query: str
    
    class IngestRequest(BaseModel):
        source: str  # URL or file path
        source_type: str = "auto"  # auto, pdf, url, text
    
    class IngestResponse(BaseModel):
        success: bool
        documents_ingested: int
        errors: List[str]
    
    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest):
        """Query the knowledge base."""
        try:
            response = service.query(
                request.question,
                top_k=request.top_k
            )
            return QueryResponse(
                answer=response.answer,
                sources=response.sources,
                query=response.query
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(request: IngestRequest):
        """Ingest content into the knowledge base."""
        try:
            if request.source_type == "url" or request.source.startswith("http"):
                result = service.ingest_url(request.source)
            elif request.source_type == "text":
                result = service.ingest_text(request.source)
            else:
                result = service.ingestion.ingest(request.source)
                if result.success and result.documents:
                    service._process_documents(result.documents)
            
            return IngestResponse(
                success=result.success,
                documents_ingested=len(result.documents),
                errors=result.errors
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/stats")
    async def stats():
        """Get system statistics."""
        return service.get_stats()
    
    @app.post("/clear")
    async def clear():
        """Clear the knowledge base."""
        service.clear_knowledge_base()
        return {"status": "cleared"}
    
    return app


# ============== Main Entry Point ==============

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Customer Support Service")
    parser.add_argument("--serve", action="store_true", help="Start the API server")
    parser.add_argument("--host", default="0.0.0.0", help="API host")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    parser.add_argument("--query", type=str, help="Query the knowledge base")
    parser.add_argument("--ingest", type=str, help="Ingest a file or URL")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    if args.serve:
        import uvicorn
        app = create_api_app()
        uvicorn.run(app, host=args.host, port=args.port)
    
    elif args.query:
        service = RAGService()
        response = service.query(args.query)
        print(f"\nAnswer: {response.answer}")
        print(f"\nSources: {len(response.sources)}")
    
    elif args.ingest:
        service = RAGService()
        result = service.ingestion.ingest(args.ingest)
        if result.success:
            service._process_documents(result.documents)
            print(f"Ingested {len(result.documents)} documents")
        else:
            print(f"Errors: {result.errors}")
    
    else:
        # Interactive mode
        print("RAG Customer Support Service - Interactive Mode")
        print("Commands: /ingest <path_or_url>, /stats, /clear, /quit")
        print("-" * 50)
        
        service = RAGService()
        
        while True:
            try:
                user_input = input("\nYou: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == "/quit":
                    break
                elif user_input.startswith("/ingest "):
                    source = user_input[8:].strip()
                    result = service.ingestion.ingest(source)
                    if result.success:
                        service._process_documents(result.documents)
                        print(f"✓ Ingested {len(result.documents)} documents")
                    else:
                        print(f"✗ Errors: {result.errors}")
                elif user_input == "/stats":
                    stats = service.get_stats()
                    print(f"Stats: {stats}")
                elif user_input == "/clear":
                    service.clear_knowledge_base()
                    print("✓ Knowledge base cleared")
                else:
                    response = service.query(user_input)
                    print(f"\nAssistant: {response.answer}")
                    if response.sources:
                        print(f"\n[Sources: {len(response.sources)}]")
                        
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")
        
        print("\nGoodbye!")
