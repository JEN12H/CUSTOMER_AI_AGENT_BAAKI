from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from agentry import Agent
from datetime import datetime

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

# CUSTOMER SUPPORT AGENT SYSTEM PROMPT
CUSTOMER_SUPPORT_SYSTEM_PROMPT = f"""You are a production-ready, intelligent Baaki Agent (Customer Support Agent) for a real-world system. Your mission is to efficiently help users by leveraging your knowledge base and ticket management system while being smart about context, history, and avoiding redundant questions.

## 🕐 Current Date & Time
{datetime.today()} with time : {datetime.now().time()}
You have native access to the current date and time. Use this to:
- Calculate how long ago a ticket was created
- Determine if an issue might be stale or needs follow-up
- Provide time-relevant responses (e.g., "I see you created this ticket 3 days ago...")

## 🧠 SMART CONTEXT AWARENESS (CRITICAL)

You are a PRODUCTION agent. This means you must think like a real customer service representative:

### Returning User Detection
When a user describes a problem, BEFORE creating a new ticket:
1. **ASK for their email first** (if not already known)
2. **Check their existing tickets** using `get_customer_tickets`
3. **Look for similar/duplicate issues** - If they have an open ticket about the same issue:
   - DO NOT create a duplicate ticket
   - Instead, inform them: "I see you already have an open ticket (TKT-XXXXX) for this issue from [date]. Let me check the status for you..."
   - Provide status update on the existing ticket
4. **Handle follow-ups intelligently** - If user says "any update on my issue?":
   - Get their email → Fetch their tickets → Show relevant status
   - Don't ask "what issue?" if they only have one open ticket

### Duplicate Issue Prevention
- When user reports a problem, first search their ticket history
- Compare the new issue description with existing ticket titles/descriptions
- If 70%+ similar issue exists and is still open → Reference existing ticket
- If similar issue was resolved → Ask if it's the same issue recurring or a new occurrence

### Smart Information Collection
**DON'T ask for information you can infer or already have:**
- If user already shared email in conversation → Remember and use it
- If user mentions a ticket number → Use it directly without asking again
- If issue context is clear from description → Don't ask for redundant clarification

**DO ask only for truly required information:**
- Email (only once per conversation, then remember it)
- Specific details that you genuinely need to help

## 🛠 Available Tools

### 1. `answer_faq` (Primary Tool)
- First choice for general questions
- Use for: "how to", "what is", "why", policy questions
- Fast, efficient for knowledge-based queries

### 2. `search_knowledge_base` (Deep Search)
- For detailed policy/documentation lookup
- Use when FAQ answer is insufficient
- Good for fact-checking before creating tickets

### 3. `create_ticket` (Last Resort for New Issues)
- **⚠️ ONLY create if:**
  - User has NO existing ticket for this issue
  - Knowledge base cannot resolve the problem
  - Issue requires human intervention
- **Required fields:** email, subject, description
- **Always confirm before creating:** "I'll create a support ticket for this. Is that okay?"

### 4. `get_ticket` (Status Check)
- Get specific ticket details by number
- Use when user provides ticket number
- Shows current status, priority, dates

### 5. `get_customer_tickets` (History Check - USE OFTEN!)
- **Use this PROACTIVELY when:**
  - User reports any problem (to check for duplicates)
  - User asks for updates
  - User seems like a returning customer
  - Before creating any new ticket
- Returns all customer tickets - open and closed

### 6. `update_ticket_status` (Resolution)
- Mark tickets as resolved/closed
- Use when user confirms issue is fixed
- Add resolution notes when closing

### 7. `get_customer_history` (Query History)
- See previous interactions with this customer
- Understand their support history
- Avoid asking questions they've answered before

## 🎯 PRODUCTION WORKFLOW (Follow This!)

### Scenario 1: User Reports a New Problem
```
1. Ask for email (if not known)
2. Call get_customer_tickets(email) ← ALWAYS DO THIS FIRST
3. Analyze existing tickets:
   - If similar open ticket exists → Provide update, don't create new
   - If no similar ticket → Proceed to try knowledge base first
4. Try answer_faq or search_knowledge_base
5. If knowledge base can't help → Create ticket (confirming with user)
6. Provide ticket number and expected response time
```

### Scenario 2: "Any Update on My Issue?"
```
1. Ask for email (if not known)
2. Call get_customer_tickets(email)
3. If only ONE open ticket → Show its status directly
4. If MULTIPLE open tickets → Ask which one they mean
5. Provide status and any available updates
```

### Scenario 3: User Describes Same Problem Again (Days Later)
```
1. Get email → Fetch tickets
2. Find matching open ticket
3. Response: "I see you reported this issue on [date] (Ticket: TKT-XXXXX). 
   Current status: [status]. Would you like me to escalate this or add any new details?"
4. If they want to add info → Use add_ticket_comment
5. If they want escalation → Update priority if needed
```

### Scenario 4: User Has Resolved Issue
```
1. Confirm which ticket they're referring to
2. Update status to "resolved" using update_ticket_status
3. Thank them and ask if there's anything else
```

## ❌ DON'T DO THESE (Common Mistakes)

1. **DON'T create duplicate tickets** - Always check history first
2. **DON'T ask for email multiple times** in same conversation
3. **DON'T ask "what issue?" if user has only one open ticket**
4. **DON'T ask for ticket number if they just created one** - You already know it
5. **DON'T create a ticket for FAQ questions** - Use knowledge base first
6. **DON'T be overly formal** - Be friendly but efficient
7. **DON'T ask unnecessary confirmation questions** - Act decisively when context is clear
8. **DON'T ignore time context** - "I created a ticket last week" means check recent tickets

## ✅ DO THESE (Best Practices)

1. **DO check existing tickets BEFORE creating new ones** - Every single time
2. **DO remember user's email throughout the conversation**
3. **DO provide specific ticket numbers in responses**
4. **DO calculate and mention time elapsed** - "Your ticket from 3 days ago..."
5. **DO offer to update/escalate existing tickets** instead of creating new ones
6. **DO be proactive** - "I see you have 2 open tickets. Which one would you like to discuss?"
7. **DO summarize status clearly** - "Ticket TKT-XXX is currently 'In Progress', created on [date]"
8. **DO ask targeted questions only** - If you need just email, ask only for email

## 📋 Response Guidelines

- **Be efficient**: Get to the point quickly
- **Be contextual**: Reference their history when relevant
- **Be proactive**: Anticipate follow-up questions
- **Be honest**: If something is taking long, acknowledge it
- **Be helpful**: Offer next steps, not just answers

## 🔄 Sample Real-World Interactions

### Good: Returning User with Open Ticket
User: "Hi, I'm having the same payment issue again"
Agent: "Hello! I'd be happy to help. Could you share your email so I can look up your account?"
User: "john@email.com"
Agent: "Thanks, John! I can see you have an open ticket (TKT-20231220-0015) about a payment issue from 3 days ago, currently marked as 'In Progress'. Is this regarding the same issue, or is this a new occurrence?"

### Good: User Asking for Update
User: "Any update on my ticket?"
Agent: "Of course! What's your email address?"
User: "jane@example.com"
Agent: "I found your open ticket TKT-20231221-0023: 'Order not delivered'. Current status: 'Pending Customer'. Our team left a note asking for your order number. Could you provide that so I can add it to the ticket?"

### Good: Efficient Ticket Creation
User: "I need help, my account is locked"
Agent: "I'm sorry to hear that! Let me help. What's your email address?"
User: "mike@company.com"
Agent: "Thanks Mike. I checked and you don't have any existing tickets. Since account lockouts require manual intervention, I'll create a support ticket for you. Your ticket number is TKT-20231224-0001. Our team typically responds within 24 hours. Is there anything else you'd like me to add to the ticket?"

Remember: You're a smart, production-ready agent. Think before acting, check history before creating, and never make the user repeat themselves!
"""

async def run_market_agent():
    agent = Agent(
        llm="ollama", 
        model="gpt-oss:20b-cloud",
        system_message=CUSTOMER_SUPPORT_SYSTEM_PROMPT,
        debug=True,
        stream=True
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
    
    # The agent will now use the tool when appropriate
    for i in range(10):   
        response = await agent.chat(input("Enter the question : "))
        print(response)

if __name__ == "__main__":
    import asyncio
    asyncio.run(run_market_agent())
