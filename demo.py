from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path
from logicore.agents import Agent

@dataclass
class ToolResult:
    """Standardized result from any tool execution."""
    success: bool
    data: Any
    message: str
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "success": self.success,
            "data": self.data,
            "message": self.message,
            "error": self.error
        }

# TOOL 1: Answer FAQ (Most Important)
def answer_faq(question: str,include_sources: bool = True) -> Dict[str, Any]:
    """
    Answer a customer's FAQ using the knowledge base.
    This is the primary tool for handling customer questions. It searches
    the knowledge base for relevant information and generates a natural
    language response.
    """
    try:
        from rag.rag_service import RAGService
        rag_service = RAGService()
        response = rag_service.query(
            question=question,
            include_sources=include_sources
        )
        
        return {
            "success": True,
            "answer": response.answer,
            "sources": response.sources,
            "documents_used": response.metadata.get("documents_retrieved", 0),
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "answer": None,
            "sources": [],
            "documents_used": 0,
            "error": str(e)
        }

# TOOL 2: Search Knowledge Base
def search_knowledge_base(query: str,top_k: int = 5) -> Dict[str, Any]:
    """
    Search the knowledge base for relevant documents.
    Use this when you need to find specific information without
    generating a complete answer. Good for fact-checking or
    gathering raw data before forming a response.
    """
    try:
        from rag.rag_service import RAGService
        rag_service = RAGService()
        documents = rag_service.retrieve_only(query, top_k=top_k)
        
        results = []
        for doc in documents:
            results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "score": doc.metadata.get("rerank_score", 0)
            })
        
        return {
            "success": True,
            "results": results,
            "count": len(results),
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "results": [],
            "count": 0,
            "error": str(e)
        }

# TOOL 3: Create Support Ticket
def create_ticket(subject: str | None,description: str | None,email: str,priority: str = "medium",category: Optional[str] = None) -> Dict[str, Any]:
    """
    Create a new support ticket for customer issues.
    """
    try:
        from rag.database import SupabaseClient, Priority
        db = SupabaseClient()

        priority_map = {
            "low": Priority.LOW,
            "medium": Priority.MEDIUM,
            "high": Priority.HIGH,
            "critical": Priority.CRITICAL
        }
        priority_enum = priority_map.get(str(priority).lower(), Priority.MEDIUM)
        # Get or create customer if email provided
        customer_id = None
        if email:
            customer = db.customers.get_or_create(email=email)
            customer_id = customer.get("id")
        
        ticket = db.tickets.create(
            title=subject,
            description=description,
            priority=priority_enum,
            customer_id=customer_id,
            category=category
        )
        
        return {
            "success": True,
            "ticket_id": ticket.get("id"),
            "ticket_number": ticket.get("ticket_number"),
            "status": ticket.get("status"),
            "priority": ticket.get("priority"),
            "created_at": ticket.get("created_at"),
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "ticket_id": None,
            "ticket_number": None,
            "status": None,
            "priority": None,
            "created_at": None,
            "error": str(e)
        }

# TOOL 4: Get Ticket Details
def get_ticket(ticket_number: Optional[str] = None,ticket_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Get details of a specific support ticket.    
    """
    try:
        from rag.database import SupabaseClient
        db = SupabaseClient()
        if ticket_number:
            ticket = db.tickets.get_by_ticket_number(ticket_number)
        elif ticket_id:
            ticket = db.tickets.get_by_id(ticket_id)
        else:
            return {
                "success": False,
                "ticket": None,
                "error": "Please provide either ticket_number or ticket_id"
            }

        if not ticket:
            return {
                "success": False,
                "ticket": None,
                "error": "Ticket not found with the given identifier"
            }
        
        return {
            "success": True,
            "ticket": ticket,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "ticket": None,
            "error": str(e)
        }

# TOOL 5: Get Customer Tickets
def get_customer_tickets(email: str,limit: int = 10) -> Dict[str, Any]:
    """
    Get all tickets for a specific customer.
    Use this when a customer asks to see their tickets, check their
    support history, or asks "list my tickets" / "show my issues".
    """
    try:
        from rag.database import SupabaseClient
        db = SupabaseClient()
        # Get customer first
        customer = db.customers.get_by_email(email)
        if not customer:
            return {
                "success": False,
                "tickets": [],
                "count": 0,
                "error": f"No customer found with email: {email}"
            }

        tickets = db.tickets.list_by_customer(customer["id"], limit=limit)
        
        return {
            "success": True,
            "tickets": tickets,
            "count": len(tickets),
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "tickets": [],
            "count": 0,
            "error": str(e)
        }

# TOOL 6: Update Ticket Status
def update_ticket_status(ticket_id: str,status: str) -> Dict[str, Any]:
    """
    Update the status of a support ticket.
    Use this when:
    - Marking a ticket as resolved after helping a customer
    - Changing ticket status based on customer feedback
    - Closing tickets that are no longer needed
    """
    try:
        from rag.database import SupabaseClient, TicketStatus
        db = SupabaseClient()
        status_map = {
            "open": TicketStatus.OPEN,
            "in_progress": TicketStatus.IN_PROGRESS,
            "pending_customer": TicketStatus.PENDING_CUSTOMER,
            "resolved": TicketStatus.RESOLVED,
            "closed": TicketStatus.CLOSED
        }
        
        status_enum = status_map.get(status.lower())
        if not status_enum:
            return {
                "success": False,
                "ticket": None,
                "error": f"Invalid status '{status}'. Valid options: {list(status_map.keys())}"
            }
        
        ticket = db.tickets.update_status(ticket_id, status_enum)
        
        return {
            "success": True,
            "ticket": ticket,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "ticket": None,
            "error": str(e)
        }
# TOOL 7: Add Comment to Ticket
def add_ticket_comment(ticket_id: str,comment: str,author: str = "AI Agent",is_internal: bool = False) -> Dict[str, Any]:
    """
    Add a comment to an existing support ticket.
    Use this to add updates, notes, or customer responses to a ticket.  
    """
    try:
        from rag.database import SupabaseClient
        db = SupabaseClient()
        comment_record = db.tickets.add_comment(
            ticket_id=ticket_id,
            author=author,
            comment_text=comment,
            is_internal=is_internal
        )
        
        return {
            "success": True,
            "comment": comment_record,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "comment": None,
            "error": str(e)
        }

# TOOL 8: List Open Tickets
def list_open_tickets(limit: int = 10) -> Dict[str, Any]:
    """
    List all open support tickets in the system.
    Use this to see pending issues that need attention.
    """
    try:
        from rag.database import SupabaseClient
        db = SupabaseClient()
        tickets = db.tickets.list_open_tickets(limit=limit)
        
        return {
            "success": True,
            "tickets": tickets,
            "count": len(tickets),
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "tickets": [],
            "count": 0,
            "error": str(e)
        }

# TOOL 9: Log Customer Query
def log_query(query_text: str,response_text: str,email: Optional[str] = None,confidence_score: Optional[float] = None,category: Optional[str] = None) -> Dict[str, Any]:
    """
    Log a customer query and AI response to the database.
    Use this to track customer interactions for analytics.
    """
    try:
        from rag.database import SupabaseClient, Priority, classify_query_priority
        db = SupabaseClient()

        priority = classify_query_priority(query_text)
        customer_id = None
        if email:
            customer = db.customers.get_or_create(email=email)
            customer_id = customer.get("id")
        
        query_record = db.queries.create(
            query_text=query_text,
            customer_id=customer_id,
            response_text=response_text,
            confidence_score=confidence_score,
            priority=priority,
            category=category,
            resolved=True
        )
        
        return {
            "success": True,
            "query_id": query_record.get("id"),
            "priority": query_record.get("priority"),
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "query_id": None,
            "priority": None,
            "error": str(e)
        }

# TOOL 10: Get Customer Query History
def get_customer_history(email: str,limit: int = 10) -> Dict[str, Any]:
    """
    Get the query history for a customer.
    Use this to understand a customer's previous interactions and issues.
    """
    try:
        from rag.database import SupabaseClient
        db = SupabaseClient()

        customer = db.customers.get_by_email(email)
        if not customer:
            return {
                "success": False,
                "history": [],
                "count": 0,
                "error": f"No customer found with email: {email}"
            }
        
        queries = db.queries.list_by_customer(customer["id"], limit=limit)
        
        return {
            "success": True,
            "history": queries,
            "count": len(queries),
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "history": [],
            "count": 0,
            "error": str(e)
        }

# TOOL 11: Add Content to Knowledge Base
def add_to_knowledge_base(content: str,source_type: str = "text") -> Dict[str, Any]:
    """
    Add new content to the knowledge base.
    Use this to expand the knowledge base with new information.
    """
    try:
        from rag.rag_service import RAGService
    
        rag_service = RAGService()
        
        if source_type == "url" or content.startswith("http"):
            result = rag_service.ingest_url(content)
        elif source_type == "pdf":
            result = rag_service.ingest_pdf(content)
        else:
            result = rag_service.ingest_text(content)
        
        return {
            "success": result.success,
            "documents_added": len(result.documents) if result.success else 0,
            "error": str(result.errors) if not result.success else None
        }
        
    except Exception as e:
        return {
            "success": False,
            "documents_added": 0,
            "error": str(e)
        }

def token_callback(text):
        # Print tokens as they arrive without newlines
        print(text, end="", flush=True)
# Load system prompt from markdown file (logicore auto-detects tools from signatures/docstrings)
def _load_system_prompt() -> str:
    prompt_path = Path(__file__).parent / "system_prompt.md"
    return prompt_path.read_text(encoding="utf-8")

async def run_market_agent():
    agent = Agent(
        llm="ollama",
        model="gpt-oss:20b-cloud",
        system_message=_load_system_prompt(),
        debug=True
    )
    
    # Register the customer support tools
    # Knowledge tools
    agent.register_tool_from_function(answer_faq)
    agent.register_tool_from_function(search_knowledge_base)
    agent.register_tool_from_function(add_to_knowledge_base)
    
    # Ticket management tools
    agent.register_tool_from_function(create_ticket)
    agent.register_tool_from_function(get_ticket)
    agent.register_tool_from_function(get_customer_tickets)
    agent.register_tool_from_function(update_ticket_status)
    agent.register_tool_from_function(add_ticket_comment)
    agent.register_tool_from_function(list_open_tickets)
    
    # Query tracking tools
    agent.register_tool_from_function(log_query)
    agent.register_tool_from_function(get_customer_history)
    
    agent.set_auto_approve_all(True)  # Enable auto-approval for ALL tools

    # The agent will now use the tool when appropriate
    print("\n=== Customer Support Agent Ready ===")
    print("Type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Agent] Exiting...")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("[Agent] Goodbye!")
            break

        try:
            # generate_walkthrough=False disables the extra 'Walkthrough Summary' LLM call
            # that fires after every response, which doubles latency and garbles the terminal.
            response = await agent.chat(user_input, generate_walkthrough=False,stream=True,callbacks={"on_token": token_callback})
            print(f"\nAgent: {response}\n")
        except KeyboardInterrupt:
            # Ctrl+C pressed while the LLM/Ollama HTTP socket is blocking
            print("\n[Agent] Generation interrupted. Type 'quit' to exit or ask another question.")
        except Exception as e:
            print(f"\n[Agent] Error: {e}\n")

if __name__ == "__main__":
    import asyncio
    try:
        asyncio.run(run_market_agent())
    except KeyboardInterrupt:
        print("\n[Agent] Shutdown complete.")
