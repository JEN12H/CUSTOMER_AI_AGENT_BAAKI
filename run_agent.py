"""
Customer Support AI Agent - Complete Entry Point

This script is the main entry point for:
1. Loading knowledge base (PDFs, URLs)
2. Running the AI Agent interactively
3. Starting the REST API server
4. Running demo scenarios

Usage:
    # Interactive agent mode (default)
    python run_agent.py
    
    # Load a PDF into knowledge base first
    python run_agent.py --load-pdf "path/to/file.pdf"
    
    # Start the API server
    python run_agent.py --api --port 8000
    
    # Run demo scenarios
    python run_agent.py --demo

Requirements:
    - Ollama running locally (ollama serve)
    - Supabase connection configured (for ticket storage)
"""

import re
import sys
import shutil
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path if needed
sys.path.insert(0, str(Path(__file__).parent))

from rag import (
    CustomerAgent, 
    AgentConfig,
    RAGService,
    RAGConfig,
    create_agent
)
from rag.data_ingestion import PDFLoader


# ============================================
# Knowledge Base Loading
# ============================================

def is_toc(text: str) -> bool:
    """Detect Table of Contents pages to filter them out."""
    dots = len(re.findall(r'\.{5,}', text))
    lines = max(len(text.split('\n')), 1)
    return dots / lines > 0.3 or len(re.findall(r'^\d+$', text, re.MULTILINE)) > 10


def load_knowledge_base(
    pdf_path: str = None,
    clear_existing: bool = False,
    rag_service: RAGService = None
) -> RAGService:
    """
    Load documents into the knowledge base.
    
    Args:
        pdf_path: Path to PDF file to load
        clear_existing: Whether to clear existing vector store
        rag_service: Existing RAGService to use (creates new if None)
        
    Returns:
        Configured RAGService instance
    """
    print("\n" + "=" * 50)
    print("📚 KNOWLEDGE BASE SETUP")
    print("=" * 50)
    
    # Clear old data if requested
    if clear_existing:
        vector_path = Path("./data/vectorstore")
        if vector_path.exists():
            shutil.rmtree(vector_path)
            print("✓ Cleared old vector store")
    
    # Create RAG service with config
    if rag_service is None:
        config = RAGConfig(
            ollama_embedding_model="mxbai-embed-large",
            ollama_llm_model="llama3.2",
            embedding_provider="ollama",
            llm_provider="ollama",
            ollama_base_url="http://localhost:11434",
            chunk_size=600,
            chunk_overlap=100,
            top_k_retrieval=8,
            top_k_rerank=4,
            enable_reranking=False,
        )
        
        system_prompt = """You are a customer support assistant.

RULES:
1. ONLY answer using the Context below.
2. If the answer is NOT in the Context, say: "I couldn't find that information."
3. Be concise and helpful.

Context:
{context}

Chat history:
{chat_history}"""
        
        print("⏳ Initializing RAG service...")
        rag_service = RAGService(config=config, system_prompt=system_prompt)
    
    # Load PDF if provided
    if pdf_path:
        print(f"📄 Loading: {pdf_path}")
        
        loader = PDFLoader()
        docs = loader.load(pdf_path)
        
        # Filter TOC pages
        filtered = [d for d in docs if not is_toc(d.page_content)]
        print(f"✓ Loaded {len(filtered)} pages (filtered TOC)")
        
        # Ingest
        print("📥 Ingesting documents...")
        rag_service._process_documents(filtered)
        print("✓ Documents ingested!")
    
    print("=" * 50 + "\n")
    return rag_service


def run_rag_only(pdf_path: str = None):
    """
    Run the RAG system in standalone mode (like old main.py).
    Just RAG queries, no agent or tickets.
    """
    print("=" * 50)
    print("🤖 RAG Customer Support System")
    print("=" * 50)
    
    # Default PDF path
    if pdf_path is None:
        pdf_path = r"C:\Users\jenish\OneDrive\Desktop\faqsfienglish .pdf"
    
    # Load knowledge base
    service = load_knowledge_base(pdf_path=pdf_path, clear_existing=True)
    
    print("=" * 50)
    print("Ask me anything! (type 'quit' to exit)")
    print("=" * 50)
    
    while True:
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




def run_interactive_agent():
    """Run the agent in interactive mode."""
    
    print("=" * 70)
    print("🤖 CUSTOMER SUPPORT AI AGENT")
    print("   Autonomous Ticket Creation Demo")
    print("=" * 70)
    
    # Configuration
    print("\n📋 Configuration:")
    print("   - LLM: Ollama (llama3.2 - local)")
    print("   - Auto-create tickets: Enabled")
    print("   - Knowledge base: Using existing vectorstore")
    print()
    
    # Create the agent
    try:
        config = AgentConfig(
            llm_provider="ollama",
            llm_model="llama3.2",
            auto_create_tickets=True,
            confidence_threshold=0.5
        )
        agent = CustomerAgent(config=config)
        print("✅ Agent initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize agent: {e}")
        print("\n💡 Troubleshooting:")
        print("   1. Make sure Ollama is running (ollama serve)")
        print("   2. Make sure you have the model: ollama pull llama3.2")
        return
    
    # Get customer email
    print("\n" + "-" * 70)
    email = input("📧 Enter your email (optional, press Enter to skip): ").strip()
    if not email:
        email = None
        print("   ⏭️  Proceeding without email tracking")
    else:
        print(f"   ✅ Session linked to: {email}")
    
    print("\n" + "=" * 70)
    print("Ready! Ask me anything. I'll help you and create tickets if needed.")
    print("-" * 70)
    print("Commands: 'quit' to exit | 'reset' to clear history | 'status' for info")
    print("=" * 70)
    
    # Demo queries to try
    demo_queries = [
        "How do I reset my password?",
        "My payment failed and I need a refund immediately!",
        "I think my account was hacked, someone made unauthorized purchases!",
        "What are your business hours?",
        "I want to speak to a manager right now!"
    ]
    
    print("\n💡 Try these example queries:")
    for i, q in enumerate(demo_queries, 1):
        print(f"   {i}. {q}")
    print()
    
    # Interactive loop
    while True:
        try:
            query = input("\n❓ You: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                # Show session summary
                summary = agent.get_session_summary()
                print("\n" + "=" * 70)
                print("📊 SESSION SUMMARY")
                print("-" * 70)
                print(f"   Total messages: {summary['messages_count']}")
                print(f"   Tickets created: {summary['tickets_count']}")
                if summary['tickets_created']:
                    print(f"   Ticket numbers: {', '.join(summary['tickets_created'])}")
                print("=" * 70)
                print("\n👋 Thank you for using Customer Support Agent. Goodbye!")
                break
            
            if query.lower() == 'reset':
                agent.reset_session()
                print("🔄 Session reset! Conversation history cleared.")
                continue
            
            if query.lower() == 'status':
                summary = agent.get_session_summary()
                print(f"\n📊 Session Status:")
                print(f"   Messages in history: {summary['messages_count']}")
                print(f"   Customer email: {summary['customer_email'] or 'Not set'}")
                print(f"   Tickets created: {summary['tickets_count']}")
                if summary['tickets_created']:
                    print(f"   Ticket numbers: {', '.join(summary['tickets_created'])}")
                continue
            
            # Check if it's a demo number
            if query.isdigit() and 1 <= int(query) <= len(demo_queries):
                query = demo_queries[int(query) - 1]
                print(f"   → Using demo query: \"{query}\"")
            
            print("\n⏳ Processing your request...")
            
            # Handle the query
            response = agent.handle_query(query, customer_email=email)
            
            # Display response
            print("\n" + "-" * 70)
            print(f"🤖 Agent:\n\n{response.answer}")
            print("-" * 70)
            
            # Show additional info
            print(f"\n📈 Query Details:")
            print(f"   Priority: {response.priority}")
            print(f"   Confidence: {response.confidence:.0%}")
            
            if response.tools_used:
                print(f"   Tools used: {', '.join(response.tools_used)}")
            
            if response.ticket_created:
                print(f"\n   📋 TICKET CREATED: {response.ticket_number}")
                print(f"   👤 A support agent will follow up with you.")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("   Please try again or type 'quit' to exit.")


def run_demo_scenarios():
    """Run predefined demo scenarios to showcase the agent."""
    
    print("=" * 70)
    print("🎬 DEMO SCENARIOS - Automatic Ticket Creation")
    print("=" * 70)
    
    try:
        agent = create_agent()
    except Exception as e:
        print(f"❌ Failed to create agent: {e}")
        return
    
    scenarios = [
        {
            "name": "Simple FAQ",
            "query": "What are your customer support hours?",
            "expected_ticket": False
        },
        {
            "name": "Urgent Issue - Refund",
            "query": "My payment failed twice and I was charged $500! I need an urgent refund!",
            "expected_ticket": True
        },
        {
            "name": "Security Concern",
            "query": "I think someone hacked my account. I see transactions I didn't make!",
            "expected_ticket": True
        },
        {
            "name": "Escalation Request",
            "query": "This is unacceptable! Let me speak to a manager immediately!",
            "expected_ticket": True
        }
    ]
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n{'='*70}")
        print(f"📺 SCENARIO {i}: {scenario['name']}")
        print(f"{'='*70}")
        print(f"💬 Customer: {scenario['query']}")
        print()
        
        response = agent.handle_query(
            scenario['query'],
            customer_email="demo@example.com"
        )
        
        print(f"🤖 Agent: {response.answer[:200]}...")
        print()
        print(f"📊 Results:")
        print(f"   - Ticket Created: {'✅ Yes' if response.ticket_created else '❌ No'}")
        if response.ticket_created:
            print(f"   - Ticket Number: {response.ticket_number}")
        print(f"   - Priority: {response.priority}")
        print(f"   - Tools Used: {', '.join(response.tools_used) or 'None'}")
        
        expected = "expected" if scenario['expected_ticket'] == response.ticket_created else "unexpected"
        status = "✅" if expected == "expected" else "⚠️"
        print(f"   - Outcome: {status} {expected.title()}")
        
        agent.reset_session()  # Reset for next scenario
    
    print(f"\n{'='*70}")
    print("🎬 Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Customer Support AI Agent - Complete Entry Point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_agent.py                    # Interactive AI Agent
  python run_agent.py --rag              # RAG-only mode (no tickets)
  python run_agent.py --load-pdf file.pdf  # Load PDF first
  python run_agent.py --api              # Start REST API server
  python run_agent.py --demo             # Run demo scenarios
        """
    )
    
    # Mode selection
    parser.add_argument(
        "--rag", 
        action="store_true",
        help="Run in RAG-only mode (no agent, no tickets)"
    )
    parser.add_argument(
        "--api", 
        action="store_true",
        help="Start the REST API server"
    )
    parser.add_argument(
        "--demo", 
        action="store_true",
        help="Run predefined demo scenarios"
    )
    
    # Options
    parser.add_argument(
        "--load-pdf",
        type=str,
        metavar="PATH",
        help="Load a PDF file into the knowledge base"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for API server (default: 8000)"
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "groq"],
        default="ollama",
        help="LLM provider to use (default: ollama)"
    )
    
    args = parser.parse_args()
    
    # Route to appropriate mode
    if args.api:
        # Start API server
        from rag.api import run_server
        run_server(port=args.port)
    
    elif args.rag:
        # RAG-only mode (like old main.py)
        run_rag_only(pdf_path=args.load_pdf)
    
    elif args.demo:
        # Demo scenarios
        run_demo_scenarios()
    
    elif args.load_pdf:
        # Load PDF then run interactive agent
        print("📚 Loading knowledge base first...")
        load_knowledge_base(pdf_path=args.load_pdf, clear_existing=True)
        run_interactive_agent()
    
    else:
        # Default: Interactive agent
        run_interactive_agent()

