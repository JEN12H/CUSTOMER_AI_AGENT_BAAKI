"""
Interactive RAG System - Terminal Based
Ask questions and get answers from your PDF knowledge base.
"""

import re
from pathlib import Path
import shutil
from rag import RAGService, RAGConfig
from rag.data_ingestion import PDFLoader

config = RAGConfig(
    ollama_embedding_model="mxbai-embed-large",
    ollama_llm_model="phi",
    embedding_provider="ollama",
    llm_provider="ollama",
    ollama_base_url="http://localhost:11434",
    chunk_size=600,
    chunk_overlap=100,
    top_k_retrieval=8,
    top_k_rerank=4,
    enable_reranking=False,
)

SYSTEM_PROMPT = """You are a customer support assistant.

RULES:
1. ONLY answer using the Context below.
2. If the answer is NOT in the Context, say: "I couldn't find that information."
3. Be concise and helpful.

Context:
{context}

Chat history:
{chat_history}"""

def is_toc(text: str) -> bool:
    """Detect Table of Contents."""
    dots = len(re.findall(r'\.{5,}', text))
    lines = max(len(text.split('\n')), 1)
    return dots / lines > 0.3 or len(re.findall(r'^\d+$', text, re.MULTILINE)) > 10


print("=" * 50)
print("🤖 RAG Customer Support System")
print("=" * 50)

# Clear old data
vector_path = Path("./data/vectorstore")
if vector_path.exists():
    shutil.rmtree(vector_path)
    print("✓ Cleared old vector store")

# Initialize
print("⏳ Initializing RAG service...")
service = RAGService(config=config, system_prompt=SYSTEM_PROMPT)

# Load PDF
pdf_path = r"C:\Users\jenish\OneDrive\Desktop\faqsfienglish .pdf"
print(f"📄 Loading: {pdf_path}")

loader = PDFLoader()
docs = loader.load(pdf_path)

# Filter TOC
filtered = [d for d in docs if not is_toc(d.page_content)]
print(f"✓ Loaded {len(filtered)} pages (filtered TOC)")

# Ingest
print("📥 Ingesting documents...")
service._process_documents(filtered)
print("✓ Ready!\n")

print("=" * 50)
print("Ask me anything! (type 'quit' to exit)")
print("=" * 50)

while True:
    # Get user input
    user_query = input("\n❓ Your question: ").strip()
    
    if not user_query:
        continue
    
    if user_query.lower() in ['quit', 'exit', 'q']:
        print("\n👋 Goodbye!")
        break
    
    # Show retrieved context
    print("\n📖 Retrieving relevant context...")
    docs = service.retrieve_only(user_query, top_k=3)
    
    for i, doc in enumerate(docs, 1):
        snippet = doc.page_content[:100].replace('\n', ' ')
        print(f"   [{i}] {snippet}...")
    
    # Get answer
    print("\n🤖 Generating answer...")
    response = service.query(user_query)
    
    print("\n" + "-" * 50)
    print(f"📝 Answer:\n{response.answer}")
    print("-" * 50)