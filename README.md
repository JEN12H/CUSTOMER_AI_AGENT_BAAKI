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

### As a REST API

```bash
# Start server
python -m rag.rag_service --serve --port 8000

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I reset my password?"}'

# Ingest
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "https://docs.example.com", "source_type": "url"}'
```

## Project Structure

```
rag/
├── __init__.py           # Package exports
├── config.py             # Configuration management
├── data_ingestion.py     # PDF, Web, Document loaders
├── embedding_generator.py # Chunking & embeddings
├── hybrid_retriever.py   # Dense + Sparse retrieval
└── rag_service.py        # Main service & API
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

## 🤖 AI Agent - Automatic Ticket Creation

The package includes an autonomous AI Agent that can automatically handle customer queries and create tickets.

### Quick Start

```bash
# Run the agent in interactive mode
python run_agent.py

# Run demo scenarios
python run_agent.py --demo
```

### Usage in Code

```python
from rag import CustomerAgent, AgentConfig, create_agent

# Simple usage
agent = create_agent()
response = agent.handle_query(
    "My payment failed and I need a refund!",
    customer_email="user@example.com"
)

print(response.answer)
if response.ticket_created:
    print(f"Ticket: {response.ticket_number}")
```

### Customizing the Agent

```python
from rag import CustomerAgent, AgentConfig

config = AgentConfig(
    llm_provider="ollama",  # default, or "groq"
    llm_model="llama3.2",   # or phi, mistral, etc.
    auto_create_tickets=True,
    confidence_threshold=0.5,
    escalation_keywords=["refund", "urgent", "manager"]
)

agent = CustomerAgent(config=config)
```

### What the Agent Does

1. **Understands Queries**: Uses LLM to understand customer intent
2. **Searches Knowledge Base**: Finds relevant answers from your docs
3. **Auto-Creates Tickets**: Triggers on urgent/billing/security issues
4. **Tracks Interactions**: Logs everything to Supabase
5. **Escalates When Needed**: Detects when human help is required

### Automatic Ticket Triggers

The agent automatically creates tickets when:
- Customer mentions billing, refunds, or payments
- Security concerns (hacked, fraud, stolen)
- Customer requests human/manager
- Knowledge base doesn't have an answer
- Urgent/emergency language detected

## Environment Variables

Add these to your `.env` file:

```env
# Required for ticket storage (Supabase)
SUPABASE_URL=your_supabase_url
SUPABASE_ANON_KEY=your_anon_key

# Optional: Groq API (if not using Ollama)
GROQ_API_KEY=your_groq_api_key_here
```

## 🌐 REST API Endpoints

The package includes a FastAPI server for integrating the agent into any application.

### Starting the API Server

```bash
# Option 1: Using python module
python -m rag.api

# Option 2: Using uvicorn directly
uvicorn rag.api:app --reload --port 8000

# Option 3: From code
from rag import run_server
run_server(port=8000)
```

### API Documentation

Once running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Available Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Send message to AI agent |
| `POST` | `/tickets` | Create a ticket directly |
| `GET` | `/tickets` | List open tickets |
| `GET` | `/tickets/{number}` | Get ticket details |
| `POST` | `/session/reset` | Reset conversation |
| `GET` | `/session/status` | Get session info |
| `POST` | `/knowledge/query` | Search knowledge base |
| `POST` | `/knowledge/answer` | Get FAQ answer |
| `GET` | `/health` | Health check |

### Example: Chat with Agent

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "My payment failed and I need help!",
    "customer_email": "user@example.com"
  }'
```

**Response:**
```json
{
  "answer": "I understand you're having payment issues...",
  "ticket_created": true,
  "ticket_number": "TKT-20231223-0001",
  "priority": "high",
  "confidence": 0.6,
  "tools_used": ["answer_faq", "create_support_ticket"],
  "session_id": "abc-123-def"
}
```

### Example: Create Ticket

```bash
curl -X POST http://localhost:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Cannot access account",
    "description": "User reports login issues after password reset",
    "priority": "high",
    "customer_email": "user@example.com"
  }'
```

### Using from JavaScript/Frontend

```javascript
// Chat with the agent
const response = await fetch('http://localhost:8000/chat', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    message: 'How do I reset my password?',
    customer_email: 'user@example.com',
    session_id: sessionId  // Optional: for conversation continuity
  })
});

const data = await response.json();
console.log(data.answer);

if (data.ticket_created) {
  console.log(`Ticket created: ${data.ticket_number}`);
}
```

## License

MIT
