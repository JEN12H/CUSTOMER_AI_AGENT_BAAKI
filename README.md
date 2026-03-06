# Customer Support AI Agent — RAG + Ticket Management System

> **A production-ready AI customer support system** combining Retrieval-Augmented Generation (RAG) with intelligent ticket management, built using LangChain, Agentry, FastAPI, and Supabase.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Full Pipeline Walkthrough](#3-full-pipeline-walkthrough)
   - [Phase 1: Knowledge Base Ingestion](#phase-1-knowledge-base-ingestion)
   - [Phase 2: Query Processing & Retrieval](#phase-2-query-processing--retrieval)
   - [Phase 3: Agent Decision & Tool Use](#phase-3-agent-decision--tool-use)
   - [Phase 4: Response & Data Storage](#phase-4-response--data-storage)
4. [Detailed File Breakdown](#4-detailed-file-breakdown)
5. [Technologies Used](#5-technologies-used)
6. [Project Structure](#6-project-structure)
7. [Configuration Reference](#7-configuration-reference)
8. [Quick Start Guide](#8-quick-start-guide)
9. [API Reference](#9-api-reference)
10. [License](#10-license)

---

## 1. Project Overview

This project implements a **complete AI-powered customer support agent** capable of:

- **Answering FAQs** by intelligently searching a custom knowledge base (e.g., company PDFs, websites) using a RAG pipeline.
- **Managing Support Tickets** by creating, updating, and tracking tickets in a Supabase (PostgreSQL) database.
- **Understanding Customer History** by looking up previous conversations and open tickets before responding.
- **Avoiding Duplicate Tickets** by checking if a customer already has an open ticket for the same issue.
- **Operating via multiple interfaces**: a terminal chat agent (`demo.py`), a REST API (`api.py`), or as a direct Python library.

### What is RAG (Retrieval-Augmented Generation)?

A large language model (LLM), on its own, only knows what it was trained on. It cannot access your company's internal documents.

**RAG solves this** by:
1. Pre-loading your documents (PDFs, websites, etc.) into a searchable vector database.
2. When a user asks a question, **first retrieving** the most relevant document chunks.
3. Then **passing those chunks** to the LLM as context alongside the question.
4. The LLM generates its answer **strictly from your documents**, not from general training data.

This makes responses accurate, grounded, and up-to-date without re-training the model.

---

## 2. System Architecture

The system is divided into two major subsystems that work together:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        KNOWLEDGE BASE (Offline)                     │
│                                                                     │
│  [ PDF / URL / Text ]                                               │
│         │                                                           │
│         ▼                                                           │
│  [ data_ingestion.py ]  ──► Extract raw text & metadata            │
│         │                                                           │
│         ▼                                                           │
│  [ embedding_generator.py ] ──► Chunk text → Generate Vectors      │
│         │                                                           │
│         ▼                                                           │
│  [ ChromaDB (Vector Store) ] ──► Persist on disk                   │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                     AGENT RUNTIME (Online / Per Query)              │
│                                                                     │
│  [ User Message ] (via terminal or REST API)                        │
│         │                                                           │
│         ▼                                                           │
│  [ demo.py / api.py ]  ──► Agentry Agent with System Prompt        │
│         │                                                           │
│         ▼                                                           │
│  Agent calls a TOOL (one of 11 registered functions)               │
│         │                                                           │
│   ┌─────┴────────────────────────────────────┐                     │
│   │                                          │                     │
│   ▼                                          ▼                     │
│ [ RAG Tools ]                     [ Ticket Tools ]                  │
│ answer_faq()                      create_ticket()                   │
│ search_knowledge_base()           get_ticket()                      │
│ add_to_knowledge_base()           get_customer_tickets()            │
│                                   update_ticket_status()            │
│   ▼                               add_ticket_comment()              │
│ [ hybrid_retriever.py ]           list_open_tickets()               │
│ Dense (Chroma) + BM25 (Sparse)         │                           │
│ → Reciprocal Rank Fusion (RRF)         ▼                           │
│ → Re-Ranking (optional)        [ database.py ]                      │
│         │                      Supabase (PostgreSQL)                │
│         ▼                                                           │
│  [ rag_service.py ]  ──► LangChain QA Chain → Final Answer        │
│         │                                                           │
│         ▼                                                           │
│  [ Agent ] ──► Synthesizes tool outputs → Final Natural Response   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. Full Pipeline Walkthrough

### Phase 1: Knowledge Base Ingestion

Before the agent can answer anything, documents must be loaded, processed, and stored.

**Step 1.1 — Document Loading (`rag/data_ingestion.py`)**

Raw documents are loaded using LangChain document loaders. The system supports:
- **PDFs** → loaded with `PyMuPDFLoader` (preserves page numbers in metadata)
- **Web URLs** → loaded with `WebBaseLoader` (fetches and parses HTML)
- **Plain Text / Markdown / DOCX** → loaded with `TextLoader` / `Docx2txtLoader`

Each loaded document becomes a LangChain `Document` object containing:
- `page_content`: The raw text of that page/section
- `metadata`: Dictionary holding source file path, page number, URL, etc.

**Step 1.2 — Text Chunking (`rag/embedding_generator.py` → `SemanticChunker`)**

Large documents cannot be fed to an LLM at once. They must be split into small, searchable **chunks**. The `SemanticChunker` class supports three strategies:

| Strategy | How It Works | When to Use |
|---|---|---|
| `recursive` (default) | Splits by `\n\n`, `\n`, `. `, space in that order of preference | General purpose |
| `semantic` | Splits at points where the topic changes (measured by embedding similarity) | Topic-rich documents |
| `token` | Splits by LLM token count exactly | Precision-critical retrieval |

Each chunk inherits the parent document's metadata and gets additional metadata: `chunk_index`, `chunk_method`, and `chunk_size`.

**Step 1.3 — Embedding (`rag/embedding_generator.py` → `EmbeddingGenerator`)**

Each text chunk is converted into a **vector (a list of ~768 floating-point numbers)** using an embedding model:

- **Ollama** (local, default): Uses `nomic-embed-text` or `mxbai-embed-large` running on your machine.
- **HuggingFace** (fallback): Uses the `all-MiniLM-L6-v2` sentence transformer model.

The mathematical idea: semantically similar sentences produce numerically close vectors, so vector databases can find "conceptually related" content even when the user's exact words differ.

**Step 1.4 — Vector Storage (`rag/embedding_generator.py` → `VectorStoreManager`)**

Vectors are persisted to a **ChromaDB** database on disk (`./data/vectorstore`). ChromaDB supports:
- Ultra-fast cosine similarity search across thousands of vectors
- Persistent storage (survives restarts)
- Collection-based namespacing via `collection_name`

---

### Phase 2: Query Processing & Retrieval

When a user asks a question at runtime:

**Step 2.1 — Hybrid Retrieval (`rag/hybrid_retriever.py`)**

The query is searched using **two independent systems in parallel**:

**Dense Retrieval (Semantic)**
- The user's query is embedded into a vector.
- ChromaDB is asked for the `top_k` chunks whose vectors are closest (cosine similarity).
- Finds chunks that are *semantically similar* even without keyword overlap.
- *Example:* "How do I cancel?" → also retrieves chunks mentioning "terminating a subscription".

**Sparse Retrieval (Keyword)**
- The query is matched using **BM25** (Best Match 25), a classical information retrieval algorithm.
- Finds chunks containing the *exact keywords* from the query.
- *Example:* "BM25 scores" → prioritizes documents literally containing "BM25 scores".

**Reciprocal Rank Fusion (RRF)**
- Both retrieval methods return ranked lists.
- RRF merges the two ranked lists into one unified ranking, using the formula:
  `score = Σ 1 / (rank + k)` for each list.
- This ensures neither method dominates — exact-keyword matches and conceptual matches are both rewarded.

**Step 2.2 — Optional Re-Ranking**
- If `enable_reranking=True`, the top retrieved chunks are re-scored by the LLM itself.
- The LLM reads each chunk and rates its relevance to the query on a 1–10 scale.
- Final results are trimmed to the `top_k_rerank` most relevant chunks.

---

### Phase 3: Agent Decision & Tool Use

**Step 3.1 — Agent setup (`demo.py` or `api.py`)**

The `agentry` framework initializes the LLM agent with:
- A detailed **system prompt** embedding a strict customer service workflow (checking for duplicate tickets, not asking for email twice, etc.)
- **11 registered Python tool functions** the LLM can call in its reasoning loop.

Each tool is a regular Python function. The LLM sees the function name and its docstring as a description, then decides *which* tool to call (if any) based on the user's message.

**Step 3.2 — Tool Selection (LLM's internal reasoning)**

For every user message, the agent runs a ReAct-style reasoning loop:
1. **Think**: "What does the user want? Do I have enough info to act?"
2. **Act**: Call the most appropriate tool function, passing arguments.
3. **Observe**: Read the tool's output (a structured dictionary).
4. **Repeat** if needed (e.g., first look up tickets, then update one).
5. **Respond**: Synthesize all observations into a final natural-language response.

The **11 available tools** are:

| Tool | What It Does |
|---|---|
| `answer_faq(question)` | Calls the RAG pipeline to answer from the knowledge base |
| `search_knowledge_base(query, top_k)` | Returns raw retrieved document chunks without generating an answer |
| `add_to_knowledge_base(content, source_type)` | Ingest new content (URL/PDF/text) into the knowledge base at runtime |
| `create_ticket(email, subject, description, priority)` | Creates a new support ticket in Supabase |
| `get_ticket(ticket_number)` | Fetches full details of a single ticket by number |
| `get_customer_tickets(email)` | Lists all past and open tickets for a given customer email |
| `update_ticket_status(ticket_id, status)` | Changes a ticket's status (e.g., `open` → `resolved`) |
| `add_ticket_comment(ticket_id, comment)` | Adds a note/comment to an existing ticket |
| `list_open_tickets(limit)` | Lists all currently open tickets across all customers |
| `log_query(query, response, email)` | Logs the conversation turn to Supabase for analytics |
| `get_customer_history(email)` | Retrieves a customer's past query history |

---

### Phase 4: Response & Data Storage

**Step 4.1 — LangChain QA Chain (`rag/rag_service.py`)**

When `answer_faq` is called, `RAGService` executes a LangChain "Retrieval QA" chain:
1. `HybridRetriever` fetches the most relevant document chunks.
2. Chunks are formatted into a context block.
3. An LLM prompt is constructed: `"Based on the following context: {context}, answer: {question}"`.
4. The LLM generates an answer strictly grounded in the retrieved chunks.
5. The response object includes the answer text, source documents used, and metadata.

**Step 4.2 — Database Operations (`rag/database.py`)**

All ticket and query data is stored in **Supabase** (a managed PostgreSQL database).

The `SupabaseClient` wraps operations into three namespaced helpers:
- **`db.customers`**: `get_by_email()`, `get_or_create()` — auto-creates customer records on first contact.
- **`db.tickets`**: `create()`, `get_by_ticket_number()`, `list_by_customer()`, `update_status()`, `add_comment()`, `list_open_tickets()`.
- **`db.queries`**: `create()`, `list_by_customer()` — logs every AI interaction for analytics.

Ticket priorities (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) and statuses (`OPEN`, `IN_PROGRESS`, `PENDING_CUSTOMER`, `RESOLVED`, `CLOSED`) are strongly typed using Python `Enum` classes.

---

## 4. Detailed File Breakdown

### Root-Level Application Scripts

---

#### `demo.py` — Interactive Terminal AI Agent

**Purpose:** The primary user-facing interface. Run this file to start a conversational loop with the AI customer support agent.

**What it does:**
1. Defines **11 standalone Python tool functions** (e.g., `answer_faq`, `create_ticket`, `get_customer_tickets`). Each function is self-contained with full error handling and returns a dictionary.
2. Defines the `CUSTOMER_SUPPORT_SYSTEM_PROMPT` — a 170-line system prompt that hard-codes the agent's personality, workflow rules (check for duplicate tickets before creating new ones), and tool usage priority.
3. Creates an `agentry.Agent` pointing to an Ollama-hosted LLM.
4. Registers all 11 tool functions with the agent via `agent.register_tool_from_function()`.
5. Enters a loop calling `await agent.chat(input(...))` for up to 10 turns.

**Key design decision:** Tool functions are defined directly in `demo.py` (not imported from `rag/agent_tools.py`) to keep the interactive script self-contained and easy to modify.

---

#### `api.py` — FastAPI REST Server

**Purpose:** Exposes the same AI agent as an HTTP REST API so frontend applications (web, mobile) can integrate with it.

**What it does:**
1. Imports all 11 tool functions and the system prompt from `demo.py`.
2. Initializes an `agentry.Agent` with `stream=False` (REST APIs need a single JSON response).
3. Registers all tools.
4. Defines a `POST /chat` endpoint accepting a `ChatRequest` body with fields: `query`, `customer_email`, `customer_name`, `ticket_number`, `additional_context`.
5. **Context Injection**: Before passing the query to the agent, it builds a silent context header from the optional fields. For example, if `customer_email` is provided, the agent is instructed to *not* ask for email again and to immediately look up the customer's tickets.
6. Returns a `ChatResponse` with the agent's text response.

**Interactive Docs:** After running `uvicorn api:app --reload`, visit `http://localhost:8000/docs` for an automatically generated Swagger UI to test all endpoints.

---

#### `main.py` — Simple RAG Console (No Agent)

**Purpose:** A minimal, standalone script to test raw document ingestion and QA without the full agent/ticket complexity.

**What it does:**
1. Configures a `RAGConfig` directly in code (no `.env` required), pointing to an Ollama model.
2. Clears the existing vector store (`./data/vectorstore`) on each run to ensure a clean state.
3. Loads a specific PDF file (`docs/faqsfienglish.pdf`) using `PDFLoader`.
4. Filters out Table of Contents pages using a custom `is_toc()` function (detects pages with many dot leaders like `......`).
5. Ingests the filtered documents into the RAG pipeline.
6. Runs an interactive `while True` loop: user types a question, the system retrieves 3 context chunks, generates an answer, and prints it.

---

### `rag/` Module — Core Engine

---

#### `rag/config.py` — Centralized Configuration

**Purpose:** A single source of truth for all system settings. Uses `pydantic-settings` to read configuration from environment variables or a `.env` file.

**Key class:** `RAGConfig(BaseSettings)` — a Pydantic model with typed fields for:
- LLM provider settings (Ollama base URL, model names, Groq API key)
- Chunking parameters (`chunk_size=512`, `chunk_overlap=50`, `min_chunk_size`, `semantic_threshold`)
- Vector store settings (ChromaDB path, collection name)
- Retrieval settings (`top_k_retrieval=10`, `top_k_rerank=5`, `dense_weight=0.7`, `sparse_weight=0.3`)
- Service settings (API host, port, log level)

**Prefix convention:** All environment variables must be prefixed with `RAG_`. E.g., `chunk_size` maps to env var `RAG_CHUNK_SIZE`. Supabase variables (`SUPABASE_URL`, etc.) have no prefix and are loaded separately.

---

#### `rag/data_ingestion.py` — Document Loading

**Purpose:** Converts raw files and web pages into LangChain `Document` objects ready for the pipeline.

**Key classes:**
- `PDFLoader` — Wraps `PyMuPDFLoader` to load PDFs page by page. Each page becomes a separate `Document` with metadata containing `source` (file path) and `page` (page number).
- `WebLoader` — Wraps `WebBaseLoader` to fetch and parse HTML from one or more URLs. Cleans whitespace and preserves source URL in metadata.
- `TextLoader` — Handles `.txt`, `.md`, and `.docx` files (using `Docx2txtLoader` for Word documents).

**Design:** All loaders return `List[Document]` using a uniform interface, making them interchangeable inside the `RAGService`.

---

#### `rag/embedding_generator.py` — Chunking & Vectorisation

**Purpose:** Takes raw `Document` objects and transforms them into numerical vectors stored in ChromaDB.

**Key classes:**

**`SemanticChunker`** — Breaks large documents into optimally-sized chunks:
- `_recursive_split()`: Default strategy. Splits on paragraph breaks (`\n\n`), then line breaks (`\n`), then sentence endings (`. `), ensuring natural reading units.
- `_semantic_split()`: Analyzes the semantic shift between sentences using the embedding model itself. Only splits where topic changes significantly (percentile threshold).
- `_token_split()`: Splits by exact LLM token count using `TokenTextSplitter`.

**`EmbeddingGenerator`** — Orchestrator for chunking + storing:
1. Calls `SemanticChunker.chunk_documents()` on the raw documents.
2. Routes each chunk through the appropriate embedding provider.
3. Calls `VectorStoreManager.add_documents()` to store vectors in ChromaDB.
4. Returns statistics: documents processed, chunks created, chunks embedded.

**`VectorStoreManager`** — ChromaDB interface:
- Manages the persistent ChromaDB connection.
- Provides `similarity_search()`, `similarity_search_with_score()`, `add_documents()`, `delete_by_ids()`, and `get_retriever()` methods.
- Uses lazy initialization (only connects to ChromaDB when first accessed).

**Embedding Providers:**
- `OllamaEmbeddingProvider` → Uses `langchain_ollama.OllamaEmbeddings` for fully local, private embeddings.
- `GroqEmbeddingProvider` → Falls back to `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) when Ollama is unavailable.

---

#### `rag/hybrid_retriever.py` — Search & Ranking

**Purpose:** Given a user query, finds the most relevant document chunks using a combination of two search strategies.

**Dense Retrieval (Vector Search):**
- Embeds the query into a vector.
- Queries ChromaDB for the `top_k` nearest neighbors using cosine similarity.
- Catches semantically similar content even if the wording differs.

**Sparse Retrieval (BM25 Keyword Search):**
- Uses LangChain's `BM25Retriever` built from all stored document chunks.
- Applies classical TF-IDF-like term frequency scoring.
- Excels at finding exact keyword matches.

**Reciprocal Rank Fusion (RRF):**
- Receives two ranked lists (one from each retrieval method).
- Computes a unified score: `score(doc) = Σ 1/(rank_i + 60)` across all lists.
- Documents appearing high in both lists receive the highest combined scores.
- Final merged list is sorted by this fused score.

**Re-Ranking (optional):**
- After RRF, if `enable_reranking=True`, the LLM is prompted to score each candidate chunk's relevance to the query (1–10).
- Results are re-sorted by LLM score, keeping only `top_k_rerank` chunks.
- More accurate but adds latency (one extra LLM call per retrieval).

---

#### `rag/rag_service.py` — Core RAG Engine

**Purpose:** The top-level `RAGService` class that ties together all pipeline components into a clean, simple interface.

**Key methods:**

| Method | Description |
|---|---|
| `ingest_pdf(path)` | Loads, chunks, and stores a PDF file |
| `ingest_url(url)` | Loads, chunks, and stores a web page |
| `ingest_text(text)` | Loads, chunks, and stores raw text |
| `query(question)` | Full RAG: retrieves context then generates an LLM answer |
| `retrieve_only(query, top_k)` | Returns retrieved document chunks without generating an answer |
| `_process_documents(docs)` | Internal: chunks and embeds a list of `Document` objects |

**The `query()` method in detail:**
1. Calls `HybridRetriever.retrieve(question)` to get the top-ranked document chunks.
2. Formats all chunks into a single context string.
3. Formats the user question + context into the configured system prompt template.
4. Calls the LLM (via LangChain's chain) with the final prompt.
5. Returns a `RAGResponse` object: `answer`, `sources`, `metadata`.

---

#### `rag/database.py` — Supabase Data Access Layer

**Purpose:** All interaction with the Supabase (PostgreSQL) backend goes through this file. It provides a clean Python API for database operations instead of raw SQL or REST calls.

**Key classes:**

**`SupabaseClient`** — Main database client initialized with `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` from environment variables. Provides three sub-clients:
- `db.customers` (`CustomerRepository`)
- `db.tickets` (`TicketRepository`)
- `db.queries` (`QueryRepository`)

**`CustomerRepository`:**
- `get_by_email(email)` — Fetches a customer record by email.
- `get_or_create(email, **kwargs)` — Fetches customer; creates one if not found. Ensures every new contact gets a database record automatically.

**`TicketRepository`:**
- `create(title, description, priority, customer_id, category)` — Creates a new ticket and auto-assigns a human-readable ticket number (e.g., `TKT-20240315-0001`).
- `get_by_ticket_number(number)` / `get_by_id(id)` — Fetch individual ticket details.
- `list_by_customer(customer_id, limit)` — Returns all tickets for a given customer, ordered by creation date.
- `update_status(ticket_id, status)` — Transitions a ticket to a new `TicketStatus`.
- `add_comment(ticket_id, author, comment_text, is_internal)` — Appends a comment record to the ticket.
- `list_open_tickets(limit)` — Returns all tickets not yet resolved or closed.

**`QueryRepository`:**
- `create(query_text, response_text, customer_id, confidence_score, priority, category)` — Logs a conversation turn for analytics.
- `list_by_customer(customer_id)` — Retrieves interaction history for a customer.

**Enums:**
- `Priority`: `LOW | MEDIUM | HIGH | CRITICAL`
- `TicketStatus`: `OPEN | IN_PROGRESS | PENDING_CUSTOMER | RESOLVED | CLOSED`

**Helper function `classify_query_priority(query_text)`:** Scans the query text for urgency keywords (e.g., "urgent", "critical", "broken", "cannot") and automatically assigns a priority level.

---

#### `rag/agent_tools.py` — Framework-Agnostic Tool Library

**Purpose:** A reusable library version of the agent tools. Unlike the standalone functions in `demo.py`, these are organized into class-based "toolkits" grouped by domain. It is used when integrating the system into other frameworks (LangChain agents, OpenAI function calling, Gemini, etc.).

**Key classes:**

- **`RAGTools`** — Wraps `answer_faq`, `search_knowledge_base`, `add_to_knowledge_base`. Uses lazy loading for `RAGService`.
- **`TicketTools`** — Wraps all Supabase ticket operations. Uses lazy loading for the database client.
- **`QueryTrackingTools`** — Wraps `log_query`, `get_customer_history`, `get_unresolved_queries`.
- **`CustomerSupportToolkit`** — Composes all three toolkits. Provides:
  - `answer_customer_question()` — End-to-end: answers question, classifies priority, logs query, optionally creates a ticket automatically.
  - `get_langchain_tools()` — Returns LangChain `Tool` and `StructuredTool` objects ready to be passed to any LangChain agent.
  - `get_function_definitions()` — Returns OpenAI-compatible JSON schemas for function-calling APIs (GPT-4, Gemini, etc.).

All tools return a `ToolResult` dataclass: `{ success: bool, data: Any, message: str, error: Optional[str] }`.

---

## 5. Technologies Used

| Technology | Role | Why It Was Chosen |
|---|---|---|
| **LangChain** | RAG pipeline, document loaders, retrievers, chains | Industry standard for LLM application building |
| **ChromaDB** | Local vector database for embedding storage | Fast, persistent, zero-config for development |
| **Ollama** | Local LLM and embedding model serving | Run powerful models privately without API costs |
| **Agentry** | Multi-turn AI agent framework with tool calling | Simplifies ReAct-loop agent creation |
| **FastAPI** | REST API server | High-performance Python web framework with auto Swagger docs |
| **Supabase** | Managed PostgreSQL database for tickets/queries | Provides a full SQL database + REST API + realtime subscriptions |
| **Pydantic** | Data validation and configuration management | Type-safe settings parsing from environment variables |
| **BM25** | Sparse keyword retrieval | Complements dense search for exact keyword matching |

---

## 6. Project Structure

```
Customer_agent/
│
├── demo.py               # Interactive terminal agent (main entry point)
├── api.py                # FastAPI REST server
├── main.py               # Simplified RAG console (no ticketing)
│
├── rag/                  # Core RAG + DB engine module
│   ├── __init__.py           # Package exports (RAGService, RAGConfig, etc.)
│   ├── config.py             # Pydantic settings & environment parsing
│   ├── data_ingestion.py     # PDF, URL, Text document loaders
│   ├── embedding_generator.py# Text chunking, embedding, ChromaDB storage
│   ├── hybrid_retriever.py   # Dense + BM25 retrieval with RRF
│   ├── rag_service.py        # Top-level RAGService orchestrator
│   ├── agent_tools.py        # Reusable class-based tool library
│   └── database.py           # Supabase ORM-like data access layer
│
├── docs/
│   ├── faqsfienglish.pdf     # Sample knowledge base PDF
│   └── SUPABASE_FRONTEND_GUIDE.md
│
├── data/
│   └── vectorstore/          # ChromaDB persisted vector database (auto-created)
│
├── .env                  # Environment variables (not committed to git)
├── pyproject.toml        # Python project metadata & dependencies
├── requirements.txt      # Pip-installable dependencies
└── LICENSE
```

---

## 7. Configuration Reference

All variables live in the `.env` file. Supabase variables have no prefix; RAG variables require the `RAG_` prefix.

### Required Variables

| Variable | Description |
|---|---|
| `SUPABASE_URL` | Your Supabase project URL (found in project settings) |
| `SUPABASE_SERVICE_ROLE_KEY` | Service role key for full database access (bypasses Row Level Security) |

### Optional RAG Variables

| Variable | Default | Description |
|---|---|---|
| `RAG_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `RAG_OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Model for generating embeddings |
| `RAG_OLLAMA_LLM_MODEL` | `llama3.2` | Model for generating answers |
| `RAG_EMBEDDING_PROVIDER` | `ollama` | `ollama` or `groq` |
| `RAG_LLM_PROVIDER` | `ollama` | `ollama` or `groq` |
| `RAG_CHUNK_SIZE` | `512` | Max characters per document chunk |
| `RAG_CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `RAG_TOP_K_RETRIEVAL` | `10` | Documents fetched before re-ranking |
| `RAG_TOP_K_RERANK` | `5` | Documents kept after re-ranking |
| `RAG_DENSE_WEIGHT` | `0.7` | Weight of vector search in RRF fusion |
| `RAG_SPARSE_WEIGHT` | `0.3` | Weight of BM25 search in RRF fusion |
| `RAG_ENABLE_RERANKING` | `false` | Enable LLM-based re-ranking (adds latency) |
| `RAG_VECTOR_STORE_PATH` | `./data/vectorstore` | ChromaDB storage directory |
| `RAG_API_PORT` | `8000` | FastAPI server port |

---

## 8. Quick Start Guide

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.ai) installed and running locally
- A Supabase account and project (free tier works)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

Or with `uv` (faster):

```bash
uv sync
```

### Step 2: Pull Ollama Models

```bash
# Embedding model (converts text to vectors)
ollama pull nomic-embed-text

# LLM model (generates answers)
ollama pull llama3.2
```

### Step 3: Configure Environment

Create a `.env` file in the project root:

```env
# Required for ticket management
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your_service_role_key_here

# Ollama settings (adjust to your installed models)
RAG_OLLAMA_EMBEDDING_MODEL=nomic-embed-text
RAG_OLLAMA_LLM_MODEL=llama3.2
RAG_OLLAMA_BASE_URL=http://localhost:11434
```

### Step 4: Run the Agent

**Terminal agent (interactive chat):**

```bash
python demo.py
```

**REST API (for frontend integration):**

```bash
uvicorn api:app --reload
# Then open http://localhost:8000/docs
```

**Simple RAG console (no ticketing):**

```bash
python main.py
```

---

## 9. API Reference

The `api.py` server exposes the following endpoints:

### `GET /`
Health check. Returns a message confirming the API is running.

### `POST /chat`

Send a message to the AI agent. Optional fields provide automatic context injection.

**Request Body:**

```json
{
  "query": "What is the status of my refund?",
  "customer_email": "jane@example.com",
  "customer_name": "Jane",
  "ticket_number": "TKT-20240315-0001",
  "additional_context": {
    "account_tier": "Premium"
  }
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `query` | string | ✅ Yes | The customer's message |
| `customer_email` | string | No | If provided, agent will auto-lookup tickets without asking |
| `customer_name` | string | No | Used to personalize greeting |
| `ticket_number` | string | No | If provided, agent will look up this specific ticket |
| `additional_context` | object | No | Any extra key-value data to inject into agent context |

**Response:**

```json
{
  "response": "Hi Jane! I can see your open ticket TKT-20240315-0001 regarding your refund is currently 'In Progress'. Our team processed it 2 days ago..."
}
```

---

## 10. License

MIT License — See [LICENSE](LICENSE) for details.
