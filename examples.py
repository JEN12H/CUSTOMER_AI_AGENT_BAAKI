"""
Example Usage of RAG System for Customer Support

This script demonstrates how to use the RAG system in different scenarios.
"""

import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def example_basic_usage():
    """
    Basic usage example - ingest and query.
    """
    from rag import RAGService
    
    print("=" * 60)
    print("Example 1: Basic RAG Usage")
    print("=" * 60)
    
    # Initialize the service
    service = RAGService()
    
    # Ingest some sample text directly
    service.ingest_text(
        """
        Password Reset Instructions:
        1. Go to the login page
        2. Click "Forgot Password"
        3. Enter your email address
        4. Check your email for a reset link
        5. Click the link and create a new password
        
        Note: Password reset links expire after 24 hours.
        If you don't receive an email, check your spam folder.
        """,
        metadata={"source": "password_help", "category": "account"}
    )
    
    service.ingest_text(
        """
        Refund Policy:
        - Full refunds are available within 30 days of purchase
        - Items must be unused and in original packaging
        - Digital products are non-refundable after download
        - Refunds are processed within 5-7 business days
        - Contact support@example.com for refund requests
        """,
        metadata={"source": "refund_policy", "category": "billing"}
    )
    
    # Query the knowledge base
    print("\nQuery 1: How do I reset my password?")
    response = service.query("How do I reset my password?")
    print(f"Answer: {response.answer}")
    print(f"Sources: {len(response.sources)}")
    
    print("\nQuery 2: What is your refund policy?")
    response = service.query("What is your refund policy?")
    print(f"Answer: {response.answer}")
    
    return service


def example_pdf_ingestion():
    """
    Example of ingesting PDF documents.
    """
    from rag import RAGService
    
    print("\n" + "=" * 60)
    print("Example 2: PDF Ingestion")
    print("=" * 60)
    
    service = RAGService()
    
    # Check if sample PDF exists
    sample_pdf = Path("./docs/sample.pdf")
    
    if sample_pdf.exists():
        result = service.ingest_pdf(str(sample_pdf))
        print(f"Ingested: {result.stats}")
    else:
        print(f"Sample PDF not found at {sample_pdf}")
        print("To test PDF ingestion, place a PDF file at ./docs/sample.pdf")
    
    return service


def example_web_ingestion():
    """
    Example of ingesting web pages.
    """
    from rag import RAGService
    
    print("\n" + "=" * 60)
    print("Example 3: Web Page Ingestion")
    print("=" * 60)
    
    service = RAGService()
    
    # Example: Ingest a documentation page
    # Note: Replace with actual URLs you want to ingest
    urls = [
        # "https://docs.example.com/getting-started",
        # "https://docs.example.com/faq",
    ]
    
    if urls:
        for url in urls:
            try:
                result = service.ingest_url(url)
                print(f"Ingested {url}: {result.stats}")
            except Exception as e:
                print(f"Failed to ingest {url}: {e}")
    else:
        print("No URLs configured. Add URLs to the 'urls' list to test.")
    
    return service


def example_langchain_tool():
    """
    Example of using RAG as a LangChain tool.
    """
    from rag import RAGService, create_rag_tool
    
    print("\n" + "=" * 60)
    print("Example 4: LangChain Tool Integration")
    print("=" * 60)
    
    # Create service and add some knowledge
    service = RAGService()
    service.ingest_text(
        "Our support hours are Monday-Friday, 9 AM to 5 PM EST. "
        "You can reach us at support@example.com or call 1-800-EXAMPLE.",
        metadata={"source": "contact", "category": "support"}
    )
    
    # Create LangChain tool
    rag_tool = create_rag_tool(service)
    
    print(f"Tool Name: {rag_tool.name}")
    print(f"Tool Description: {rag_tool.description}")
    
    # Use the tool
    result = rag_tool.invoke("What are your support hours?")
    print(f"\nTool Result: {result}")
    
    return rag_tool


def example_hybrid_retrieval():
    """
    Example demonstrating hybrid retrieval with re-ranking.
    """
    from rag import HybridRetriever
    from langchain_core.documents import Document
    
    print("\n" + "=" * 60)
    print("Example 5: Hybrid Retrieval with Re-ranking")
    print("=" * 60)
    
    # Create retriever
    retriever = HybridRetriever()
    
    # Add documents
    documents = [
        Document(
            page_content="Python is a programming language known for its simple syntax.",
            metadata={"topic": "python", "type": "definition"}
        ),
        Document(
            page_content="JavaScript is primarily used for web development.",
            metadata={"topic": "javascript", "type": "definition"}
        ),
        Document(
            page_content="Machine learning with Python uses libraries like TensorFlow and PyTorch.",
            metadata={"topic": "ml", "type": "tutorial"}
        ),
        Document(
            page_content="Python web frameworks include Django and Flask.",
            metadata={"topic": "python", "type": "tutorial"}
        ),
    ]
    
    retriever.add_documents(documents)
    
    # Retrieve with different queries
    queries = [
        "What is Python?",
        "How to do machine learning?",
        "Web development frameworks"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        results = retriever.retrieve(query, top_k=2, rerank=False)
        
        for i, doc in enumerate(results, 1):
            score = doc.metadata.get("rrf_score", "N/A")
            print(f"  {i}. Score: {score:.4f} - {doc.page_content[:50]}...")
    
    return retriever


def example_api_server():
    """
    Example of running the RAG API server.
    """
    print("\n" + "=" * 60)
    print("Example 6: REST API Server")
    print("=" * 60)
    
    print("""
To start the API server, run:

    python -m rag.rag_service --serve --port 8000

API Endpoints:
    POST /query     - Query the knowledge base
    POST /ingest    - Ingest content
    GET  /stats     - Get system statistics
    POST /clear     - Clear the knowledge base

Example curl commands:

    # Query
    curl -X POST http://localhost:8000/query \\
        -H "Content-Type: application/json" \\
        -d '{"question": "How do I reset my password?"}'
    
    # Ingest URL
    curl -X POST http://localhost:8000/ingest \\
        -H "Content-Type: application/json" \\
        -d '{"source": "https://docs.example.com", "source_type": "url"}'
    
    # Get stats
    curl http://localhost:8000/stats
""")


def example_custom_config():
    """
    Example of using custom configuration.
    """
    from rag import RAGConfig, RAGService
    
    print("\n" + "=" * 60)
    print("Example 7: Custom Configuration")
    print("=" * 60)
    
    # Create custom config
    config = RAGConfig(
        # Use different Ollama models
        ollama_embedding_model="mxbai-embed-large",
        ollama_llm_model="llama3.2",
        
        # Adjust chunking
        chunk_size=256,
        chunk_overlap=50,
        
        # Adjust retrieval
        top_k_retrieval=15,
        top_k_rerank=5,
        dense_weight=0.6,
        sparse_weight=0.4,
        
        # Enable/disable re-ranking
        enable_reranking=True,
    )
    
    print(f"Embedding Model: {config.ollama_embedding_model}")
    print(f"LLM Model: {config.ollama_llm_model}")
    print(f"Chunk Size: {config.chunk_size}")
    print(f"Dense/Sparse Weights: {config.dense_weight}/{config.sparse_weight}")
    
    # Create service with custom config
    # service = RAGService(config=config)
    
    return config


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("RAG System Examples")
    print("=" * 60)
    print("\nMake sure you have:")
    print("1. Ollama running with an embedding model (e.g., nomic-embed-text)")
    print("2. An LLM model pulled (e.g., llama3.2)")
    print("3. Required dependencies installed (pip install -r requirements.txt)")
    print("\n")
    
    try:
        # Run examples
        example_basic_usage()
        example_custom_config()
        example_api_server()
        
        # These examples require additional setup
        # example_pdf_ingestion()
        # example_web_ingestion()
        # example_langchain_tool()
        # example_hybrid_retrieval()
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure Ollama is running and the required models are available.")
        print("Run: ollama pull nomic-embed-text && ollama pull llama3.2")


if __name__ == "__main__":
    main()
