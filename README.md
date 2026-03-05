# RAG System for Customer Support Agent

A robust, production-ready RAG (Retrieval-Augmented Generation) system built with **LangChain** for customer support applications.

## Features

- 📥 **Multi-Source Ingestion**: PDF, Web URLs, Documents (docx, txt, md)
- 🧠 **Semantic Chunking**: Meaning-based text splitting using LangChain splitters
- 🔍 **Hybrid Retrieval**: Dense (vector) + Sparse (BM25) search with rank fusion
- 🎯 **Re-Ranking**: LLM or Cross-Encoder based relevance scoring
- 🤖 **Flexible LLM Support**: Ollama (local) + Groq (cloud)
- 🔌 **Multiple Interfaces**: Python API, LangChain Tools, REST API

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Setup Ollama (Local LLM)

```bash
# Install Ollama from https://ollama.ai

# Pull required models
ollama pull nomic-embed-text   # For embeddings
ollama pull llama3.2           # For LLM
```

### 3. Configure (Optional)

Copy `.env.example` to `.env` and customize:

```bash
cp .env.example .env
```

### 4. Use the RAG System

```python
from rag import RAGService

# Initialize
service = RAGService()

# Ingest knowledge base
service.ingest_pdf("docs/manual.pdf")
service.ingest_url("https://docs.example.com/faq")
service.ingest_text("Your company policies here...")

# Query
response = service.query("How do I reset my password?")
print(response.answer)
print(response.sources)
```

## Usage Modes

### As a Python Library

```python
from rag import RAGService, HybridRetriever

# Full RAG with answer generation
service = RAGService()
response = service.query("What is your refund policy?")

# Just retrieval (bring your own LLM)
retriever = HybridRetriever()
retriever.add_documents(documents)
results = retriever.retrieve("search query")
```

### As a LangChain Tool

```python
from rag import create_rag_tool, RAGService

# Create tool
service = RAGService()
service.ingest_pdf("knowledge_base.pdf")

rag_tool = create_rag_tool(service)

# Use in LangChain agent
from langchain.agents import initialize_agent
agent = initialize_agent([rag_tool], llm, agent="zero-shot-react-description")
```

### As a REST API (FastAPI)

We have provided a robust FastAPI wrapper (`api.py`) so frontend teams can integrate the Agent seamlessly. It includes automatically generated Swagger documentation and supports contextual prompts.

```bash
# Start the FastAPI server
uvicorn api:app --reload
```

Once running, visit **http://localhost:8000/docs** in your browser to test the API directly via the interactive Swagger UI.

**Endpoint:** `POST /chat`

**Example Frontend Payload:**
```json
{
  "query": "What is the status of my refund?",
  "customer_email": "jane@example.com",
  "customer_name": "Jane",
  "additional_context": {
    "account_tier": "Premium"
  }
}
```
*Note: By passing `customer_email`, the AI Agent will automatically lookup ticket history without forcing the user to type in their ticket number.*

## Project Structure

```
Customer_agent/
├── api.py                # FastAPI server & endpoints for frontend
├── demo.py               # Terminal-based AI Agent using agentry
├── rag/
│   ├── __init__.py           # Package exports
│   ├── agent_tools.py        # Framework-agnostic agent capabilities
│   ├── config.py             # Configuration management
│   ├── data_ingestion.py     # PDF, Web, Document loaders
│   ├── database.py           # Supabase connection & helpers
│   ├── embedding_generator.py# Chunking & embeddings
│   ├── hybrid_retriever.py   # Dense + Sparse retrieval
│   └── rag_service.py        # Main engine logic
```

## Configuration

Key settings in `.env` or environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `RAG_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL |
| `RAG_OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model |
| `RAG_OLLAMA_LLM_MODEL` | `llama3.2` | LLM for answers |
| `RAG_GROQ_API_KEY` | - | Groq API key (optional) |
| `RAG_CHUNK_SIZE` | `512` | Target chunk size |
| `RAG_TOP_K_RETRIEVAL` | `10` | Initial retrieval count |
| `RAG_TOP_K_RERANK` | `5` | Final results after rerank |
| `RAG_ENABLE_RERANKING` | `true` | Enable LLM re-ranking |

## Components

### 1. Data Ingestion (`data_ingestion.py`)

Uses LangChain document loaders:
- `PyMuPDFLoader` for PDFs
- `WebBaseLoader` for URLs
- `TextLoader`, `Docx2txtLoader` for documents

### 2. Embedding Generator (`embedding_generator.py`)

- **Semantic Chunking**: `RecursiveCharacterTextSplitter`, `SemanticChunker`
- **Embeddings**: `OllamaEmbeddings`, `HuggingFaceEmbeddings`
- **Vector Store**: `Chroma` with persistence

### 3. Hybrid Retriever (`hybrid_retriever.py`)

- **Dense Retrieval**: Vector similarity via Chroma
- **Sparse Retrieval**: BM25 keyword matching
- **Fusion**: Reciprocal Rank Fusion (RRF)
- **Re-Ranking**: LLM or Cross-Encoder scoring

### 4. RAG Service (`rag_service.py`)

- Unified interface for all components
- LangChain chain integration
- FastAPI endpoints
- CLI interface

## Examples

See `examples.py` for complete usage examples:

```bash
python examples.py
```

## License

MIT
