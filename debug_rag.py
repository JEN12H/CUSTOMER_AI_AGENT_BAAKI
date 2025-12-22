"""
Fixed RAG with TOC filtering.
Filters out Table of Contents pages that confuse retrieval.
"""

import re
from pathlib import Path
import shutil
from rag import RAGService, RAGConfig
from rag.data_ingestion import PDFLoader
from langchain_core.documents import Document

# =============================================================
# STEP 1: Clear old vector store
# =============================================================
print("🗑️ Clearing old vector store...")
vector_store_path = Path("./data/vectorstore")
if vector_store_path.exists():
    shutil.rmtree(vector_store_path)
    print("   ✓ Deleted old vector store")

# =============================================================
# STEP 2: Load PDF and FILTER OUT Table of Contents
# =============================================================
print("\n📄 Loading PDF...")

pdf_path = r"C:\Users\jenish\Downloads\Customer FAQ Guide.pdf"
loader = PDFLoader()
documents = loader.load(pdf_path)

print(f"   Original: {len(documents)} pages")

def is_table_of_contents(text: str) -> bool:
    """Detect if a page is a Table of Contents."""
    # TOC patterns: lots of dots, page numbers, section numbers
    dots_pattern = r'\.{5,}'  # 5+ consecutive dots
    
    # Count TOC indicators
    dot_lines = len(re.findall(dots_pattern, text))
    total_lines = len(text.split('\n'))
    
    # If more than 30% of content has dot patterns, likely TOC
    if total_lines > 0 and dot_lines / total_lines > 0.3:
        return True
    
    # Check for excessive page number patterns (standalone numbers)
    standalone_numbers = len(re.findall(r'^\d+$', text, re.MULTILINE))
    if standalone_numbers > 10:
        return True
    
    return False

# Filter documents
filtered_docs = []
for i, doc in enumerate(documents):
    if is_table_of_contents(doc.page_content):
        print(f"   ⏭️ Skipping page {i+1} (Table of Contents)")
    else:
        filtered_docs.append(doc)
        print(f"   ✓ Keeping page {i+1} (Content)")

print(f"\n   Filtered: {len(filtered_docs)} pages (removed TOC)")

# =============================================================
# STEP 3: Setup RAG with better config
# =============================================================
print("\n🔧 Setting up RAG service...")

config = RAGConfig(
    ollama_embedding_model="mxbai-embed-large",
    ollama_llm_model="gpt-oss:20b-cloud",
    embedding_provider="ollama",
    llm_provider="ollama",
    
    # Larger chunks for complete Q&A pairs
    chunk_size=600,
    chunk_overlap=100,
    
    # Retrieval settings
    top_k_retrieval=8,
    top_k_rerank=4,
    enable_reranking=False,
)

# Custom strict prompt
STRICT_PROMPT = """You are a customer support assistant for a Digital Ledger App.

RULES:
1. ONLY answer using the Context below.
2. If the Context doesn't have the answer, say: "I couldn't find that information."
3. Be concise and helpful.
4. Quote relevant parts from the Context.

Context:
{context}

Chat history:
{chat_history}"""

service = RAGService(config=config, system_prompt=STRICT_PROMPT)

# =============================================================
# STEP 4: Ingest FILTERED documents
# =============================================================
print("\n� Ingesting filtered documents...")

# Process the filtered documents directly
service._process_documents(filtered_docs)
print(f"   ✓ Processed {len(filtered_docs)} pages")

# =============================================================
# STEP 5: Test retrieval with GOOD chunks
# =============================================================
print("\n" + "="*60)
print("🔍 TESTING RETRIEVAL (After TOC filtering):")
print("="*60)

queries = [
    "What are the payment methods?",
]

for query in queries:
    print(f"\n❓ {query}")
    docs = service.retrieve_only(query, top_k=2)
    for j, doc in enumerate(docs):
        # Check if it's still TOC (dots pattern)
        content = doc.page_content[:250]
        has_dots = ". . . ." in content
        status = "⚠️ TOC!" if has_dots else "✓"
        print(f"   [{j+1}] {status} {content[:200]}...")

# =============================================================
# STEP 6: Test full query with answer
# =============================================================
print("\n" + "="*60)
print("🤖 FULL QUERY TEST:")
print("="*60)

test_query = "How do I send payment reminders?"
print(f"\n❓ {test_query}")

response = service.query(test_query)
print(f"\n📝 Answer:\n{response.answer}")
