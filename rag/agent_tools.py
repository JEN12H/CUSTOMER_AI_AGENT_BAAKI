import logging
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass
from enum import Enum

@dataclass
class ToolResult:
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
    def __str__(self) -> str:
        if self.success:
            return f"{self.message}\n\nData: {self.data}"
        return f"Error: {self.error}"

# RAG Tools - FAQ and Knowledge Base
class RAGTools:

    def __init__(self, rag_service=None):
        self._rag_service = rag_service
        self._initialized = False
    
    @property
    def rag_service(self):
        """Lazy load RAG service."""
        if self._rag_service is None:
            from .rag_service import RAGService
            self._rag_service = RAGService()
            self._initialized = True
        return self._rag_service
# Answer a customer's FAQ using the knowledge base.
    def answer_faq(self,question: str,include_sources: bool = True) -> ToolResult:
        try:
            response = self.rag_service.query(
                question=question,
                include_sources=include_sources
            )
            
            result_data = {
                "answer": response.answer,
                "sources": response.sources,
                "documents_used": response.metadata.get("documents_retrieved", 0)
            }
            
            return ToolResult(
                success=True,
                data=result_data,
                message=response.answer
            )
            
        except Exception as e:
            logger.error(f"FAQ answering failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message="Failed to answer the question",
                error=str(e)
            )
# Search the knowledge base for relevant documents.
    def search_knowledge_base(self,query: str,top_k: int = 5) -> ToolResult:
        try:
            documents = self.rag_service.retrieve_only(query, top_k=top_k)
        
            results = []
            for doc in documents:
                results.append({
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "score": doc.metadata.get("rerank_score", 0)
                })
            
            return ToolResult(
                success=True,
                data=results,
                message=f"Found {len(results)} relevant documents"
            )
            
        except Exception as e:
            logger.error(f"Knowledge base search failed: {e}")
            return ToolResult(
                success=False,
                data=[],
                message="Search failed",
                error=str(e)
            )
# Add new content to the knowledge base.    
    def add_to_knowledge_base(self,content: str,source_type: str = "text",metadata: Optional[Dict] = None) -> ToolResult:
        try:
            if source_type == "url" or content.startswith("http"):
                result = self.rag_service.ingest_url(content)
            elif source_type == "pdf":
                result = self.rag_service.ingest_pdf(content)
            else:
                result = self.rag_service.ingest_text(content, metadata)
            
            return ToolResult(
                success=result.success,
                data=result.stats,
                message=f"Successfully added {len(result.documents)} document(s) to knowledge base" if result.success else "Failed to add content",
                error=None if result.success else str(result.errors)
            )
            
        except Exception as e:
            logger.error(f"Knowledge base ingestion failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message="Failed to add content",
                error=str(e)
            )
    
    def get_rag_stats(self) -> ToolResult:
        try:
            stats = self.rag_service.get_stats()
            return ToolResult(
                success=True,
                data=stats,
                message=f"RAG system stats retrieved"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                message="Failed to get stats",
                error=str(e)
            )

# Ticket Management Tools
class TicketTools:
    """
    Tools for support ticket management and retrieval in supabase.
    """
    def __init__(self, db_client=None):
        self._db = db_client
    
    @property
    def db(self):
        if self._db is None:
            from .database import get_db
            self._db = get_db()
        return self._db
    
    def create_ticket(self,title: str,description: str,priority: str = "medium",customer_email: Optional[str] = None,category: Optional[str] = None,tags: Optional[List[str]] = None) -> ToolResult:

        try:
            from .database import Priority
            priority_map = {
                "low": Priority.LOW,
                "medium": Priority.MEDIUM,
                "high": Priority.HIGH,
                "critical": Priority.CRITICAL
            }
            priority_enum = priority_map.get(priority.lower(), Priority.MEDIUM)
            # Get or create customer if email provided
            customer_id = None
            if customer_email:
                customer = self.db.customers.get_or_create(email=customer_email)
                customer_id = customer.get("id")
            
            # Create the ticket
            ticket = self.db.tickets.create(
                title=title,
                description=description,
                priority=priority_enum,
                customer_id=customer_id,
                category=category,
                tags=tags
            )
            
            return ToolResult(
                success=True,
                data={
                    "ticket_id": ticket.get("id"),
                    "ticket_number": ticket.get("ticket_number"),
                    "status": ticket.get("status"),
                    "priority": ticket.get("priority"),
                    "created_at": ticket.get("created_at")
                },
                message=f"Ticket created successfully: {ticket.get('ticket_number')}"
            )
            
        except Exception as e:
            logger.error(f"Ticket creation failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message="Failed to create ticket",
                error=str(e)
            )
    
    def get_ticket(self,ticket_number: Optional[str] = None,ticket_id: Optional[str] = None) -> ToolResult:

        try:
            if ticket_number:
                ticket = self.db.tickets.get_by_ticket_number(ticket_number)
            elif ticket_id:
                ticket = self.db.tickets.get_by_id(ticket_id)
            else:
                return ToolResult(
                    success=False,
                    data=None,
                    message="Please provide ticket_number or ticket_id",
                    error="Missing identifier"
                )
            
            if not ticket:
                return ToolResult(
                    success=False,
                    data=None,
                    message="Ticket not found",
                    error="No ticket with the given identifier"
                )
            
            return ToolResult(
                success=True,
                data=ticket,
                message=f"Found ticket: {ticket.get('ticket_number')}"
            )
            
        except Exception as e:
            logger.error(f"Get ticket failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message="Failed to get ticket",
                error=str(e)
            )
    
    def update_ticket_status(self,ticket_id: str,status: str) -> ToolResult:
        try:
            from .database import TicketStatus
            status_map = {
                "open": TicketStatus.OPEN,
                "in_progress": TicketStatus.IN_PROGRESS,
                "pending_customer": TicketStatus.PENDING_CUSTOMER,
                "resolved": TicketStatus.RESOLVED,
                "closed": TicketStatus.CLOSED
            }
            status_enum = status_map.get(status.lower())
            if not status_enum:
                return ToolResult(
                    success=False,
                    data=None,
                    message=f"Invalid status. Valid options: {list(status_map.keys())}",
                    error="Invalid status"
                )
            ticket = self.db.tickets.update_status(ticket_id, status_enum)
            return ToolResult(
                success=True,
                data=ticket,
                message=f"Ticket status updated to: {status}"
            )
            
        except Exception as e:
            logger.error(f"Update ticket status failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message="Failed to update ticket status",
                error=str(e)
            )
    
    def add_ticket_comment(self,ticket_id: str,comment: str,author: str = "AI Agent",is_internal: bool = False) -> ToolResult:
        try:
            comment_record = self.db.tickets.add_comment(
                ticket_id=ticket_id,
                author=author,
                comment_text=comment,
                is_internal=is_internal
            )
        
            return ToolResult(
                success=True,
                data=comment_record,
                message="Comment added to ticket"
            )
            
        except Exception as e:
            logger.error(f"Add comment failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message="Failed to add comment",
                error=str(e)
            )
    
    def list_open_tickets(self,limit: int = 10) -> ToolResult:
        try:
            tickets = self.db.tickets.list_open_tickets(limit=limit)
            
            return ToolResult(
                success=True,
                data=tickets,
                message=f"Found {len(tickets)} open ticket(s)"
            )
            
        except Exception as e:
            logger.error(f"List open tickets failed: {e}")
            return ToolResult(
                success=False,
                data=[],
                message="Failed to list tickets",
                error=str(e)
            )
    
    def get_customer_tickets(self,customer_email: str,limit: int = 10) -> ToolResult:
        try:
            customer = self.db.customers.get_by_email(customer_email)
            if not customer:
                return ToolResult(
                    success=False,
                    data=[],
                    message="Customer not found",
                    error=f"No customer with email: {customer_email}"
                )
            
            tickets = self.db.tickets.list_by_customer(customer["id"], limit=limit)
            
            return ToolResult(
                success=True,
                data=tickets,
                message=f"Found {len(tickets)} ticket(s) for customer"
            )
    
        except Exception as e:
            logger.error(f"Get customer tickets failed: {e}")
            return ToolResult(
                success=False,
                data=[],
                message="Failed to get tickets",
                error=str(e)
            )

# Query Tracking Tools
class QueryTrackingTools:
    def __init__(self, db_client=None):
        self._db = db_client
    
    @property
    def db(self):
        if self._db is None:
            from .database import get_db
            self._db = get_db()
        return self._db
    
    def log_query(self,query_text: str,response_text: str,customer_email: Optional[str] = None,confidence_score: Optional[float] = None,sources: Optional[List[Dict]] = None,category: Optional[str] = None) -> ToolResult:
        try:
            from .database import Priority, classify_query_priority
        
            priority = classify_query_priority(query_text)
        
            customer_id = None
            if customer_email:
                customer = self.db.customers.get_or_create(email=customer_email)
                customer_id = customer.get("id")
            
            query_record = self.db.queries.create(
                query_text=query_text,
                customer_id=customer_id,
                response_text=response_text,
                confidence_score=confidence_score,
                sources=sources,
                priority=priority,
                category=category,
                resolved=True 
            )
            return ToolResult(
                success=True,
                data={
                    "query_id": query_record.get("id"),
                    "priority": query_record.get("priority"),
                    "resolved": query_record.get("resolved")
                },
                message=f"Query logged (priority: {priority.value})"
            )
            
        except Exception as e:
            logger.error(f"Log query failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message="Failed to log query",
                error=str(e)
            )
    
    def get_customer_history(self,customer_email: str,limit: int = 10) -> ToolResult:

        try:
            customer = self.db.customers.get_by_email(customer_email)
            if not customer:
                return ToolResult(
                    success=False,
                    data=[],
                    message="Customer not found",
                    error=f"No customer with email: {customer_email}"
                )
            
            queries = self.db.queries.list_by_customer(customer["id"], limit=limit)
            
            return ToolResult(
                success=True,
                data=queries,
                message=f"Found {len(queries)} previous interaction(s)"
            )
            
        except Exception as e:
            logger.error(f"Get customer history failed: {e}")
            return ToolResult(
                success=False,
                data=[],
                message="Failed to get history",
                error=str(e)
            )
    
    def get_unresolved_queries(self,limit: int = 20) -> ToolResult:

        try:
            queries = self.db.queries.list_unresolved_high_priority(limit=limit)
            
            return ToolResult(
                success=True,
                data=queries,
                message=f"Found {len(queries)} unresolved high-priority queries"
            )
            
        except Exception as e:
            logger.error(f"Get unresolved queries failed: {e}")
            return ToolResult(
                success=False,
                data=[],
                message="Failed to get queries",
                error=str(e)
            )

class CustomerSupportToolkit:
    def __init__(self,rag_service=None,db_client=None,auto_ticket_threshold: float = 0.5,auto_log_queries: bool = True):
        """
        Initialize the customer support toolkit.
        """
        self.rag_tools = RAGTools(rag_service)
        self.ticket_tools = TicketTools(db_client)
        self.query_tools = QueryTrackingTools(db_client)
        
        self.auto_ticket_threshold = auto_ticket_threshold
        self.auto_log_queries = auto_log_queries
    
    def answer_customer_question(self,query: str,customer_email: Optional[str] = None,auto_create_ticket: bool = True) -> Dict[str, Any]:
        from .database import classify_query_priority, should_create_ticket
        
        result = {
            "answer": None,
            "sources": [],
            "priority": None,
            "query_logged": False,
            "ticket_created": False,
            "ticket_number": None,
            "needs_human": False,
            "confidence": None
        }
        # 1. Answer the question using RAG
        rag_result = self.rag_tools.answer_faq(query)
        if rag_result.success:
            result["answer"] = rag_result.data["answer"]
            result["sources"] = rag_result.data.get("sources", [])
            # Estimate confidence based on sources found
            docs_used = rag_result.data.get("documents_used", 0)
            result["confidence"] = min(docs_used * 0.2, 1.0)  # More sources = higher confidence
        else:
            result["answer"] = "I'm sorry, I couldn't find an answer to your question. Let me create a support ticket for you."
            result["confidence"] = 0.0
            result["needs_human"] = True
        
        # 2. Classify priority
        priority = classify_query_priority(query)
        result["priority"] = priority.value
        
        # 3. Log the query if enabled
        if self.auto_log_queries:
            log_result = self.query_tools.log_query(
                query_text=query,
                response_text=result["answer"],
                customer_email=customer_email,
                confidence_score=result["confidence"],
                sources=result["sources"]
            )
            result["query_logged"] = log_result.success
        
        # 4. Create ticket if needed
        if auto_create_ticket and should_create_ticket(priority.value,result["confidence"],self.auto_ticket_threshold):
            ticket_result = self.ticket_tools.create_ticket(
                title=f"[AUTO] {query[:50]}...",
                description=f"Customer Query:\n{query}\n\nAI Response:\n{result['answer']}",
                priority=priority.value,
                customer_email=customer_email,
                category="auto_generated"
            )
            
            if ticket_result.success:
                result["ticket_created"] = True
                result["ticket_number"] = ticket_result.data.get("ticket_number")
                result["needs_human"] = True
        
        return result
    
    def get_langchain_tools(self) -> List:
        try:
            from langchain.tools import Tool, StructuredTool
            from pydantic import BaseModel, Field
        except ImportError:
            raise ImportError("Install langchain: pip install langchain")
        
        tools = []
        # 1. FAQ/Knowledge Base Tool
        tools.append(Tool(
            name="answer_faq",
            description=(
                "Answer customer FAQs and questions using the knowledge base. "
                "Use this tool to find information about products, services, policies, "
                "and common customer queries. Input should be the customer's question."
            ),
            func=lambda q: self.rag_tools.answer_faq(q).message
        ))
        
        # 2. Search Knowledge Base Tool
        tools.append(Tool(
            name="search_knowledge_base",
            description=(
                "Search the knowledge base for specific information without generating "
                "a complete answer. Use when you need raw documents or facts."
            ),
            func=lambda q: str(self.rag_tools.search_knowledge_base(q).data)
        ))

        # 3. Create Ticket Tool
        class CreateTicketInput(BaseModel):
            title: str = Field(description="Brief title describing the issue")
            description: str = Field(description="Detailed description of the problem")
            priority: str = Field(description="Priority level: low, medium, high, or critical", default="medium")
            customer_email: Optional[str] = Field(description="Customer's email address", default=None)
            category: Optional[str] = Field(description="Issue category like billing, technical, account", default=None)
        
        def create_ticket_func(title: str, description: str, priority: str = "medium", 
                              customer_email: str = None, category: str = None) -> str:
            result = self.ticket_tools.create_ticket(
                title=title,
                description=description,
                priority=priority,
                customer_email=customer_email,
                category=category
            )
            return result.message
        
        tools.append(StructuredTool.from_function(
            func=create_ticket_func,
            name="create_support_ticket",
            description=(
                "Create a support ticket for issues that require human assistance. "
                "Use when: customer has urgent issues, RAG couldn't answer confidently, "
                "customer requests human support, or issue needs manual intervention."
            ),
            args_schema=CreateTicketInput
        ))
        
        # 4. Get Ticket Tool
        tools.append(Tool(
            name="get_ticket_status",
            description=(
                "Get the status and details of a support ticket. "
                "Input should be the ticket number (e.g., TKT-20231222-0001)."
            ),
            func=lambda num: str(self.ticket_tools.get_ticket(ticket_number=num).data)
        ))
        
        # 5. Get Customer History Tool
        tools.append(Tool(
            name="get_customer_history",
            description=(
                "Get the previous interactions and tickets for a customer. "
                "Input should be the customer's email address."
            ),
            func=lambda email: str(self.query_tools.get_customer_history(email).data)
        ))
        
        # 6. View My Tickets Tool (Customer can see all their tickets)
        def view_my_tickets_func(customer_email: str) -> str:
            result = self.ticket_tools.get_customer_tickets(customer_email)
            if not result.success:
                return result.message
            
            tickets = result.data
            if not tickets:
                return f"No tickets found for {customer_email}"
            
            # Format tickets in a readable way
            output = f"📋 Found {len(tickets)} ticket(s) for {customer_email}:\n\n"
            for i, ticket in enumerate(tickets, 1):
                output += f"─────────────────────────────\n"
                output += f"🎫 Ticket #{i}: {ticket.get('ticket_number', 'N/A')}\n"
                output += f"   Title: {ticket.get('title', 'N/A')}\n"
                output += f"   Status: {ticket.get('status', 'N/A')}\n"
                output += f"   Priority: {ticket.get('priority', 'N/A')}\n"
                output += f"   Created: {ticket.get('created_at', 'N/A')}\n"
                if ticket.get('resolved_at'):
                    output += f"   Resolved: {ticket.get('resolved_at')}\n"
            
            return output
        
        tools.append(Tool(
            name="view_my_tickets",
            description=(
                "Allow a customer to view all of their support tickets. "
                "Use this when a customer wants to see their ticket history or check on their existing tickets. "
                "Input should be the customer's email address."
            ),
            func=view_my_tickets_func
        ))
        # 6. Complete Customer Support Tool
        class CustomerQuestionInput(BaseModel):
            question: str = Field(description="The customer's question")
            customer_email: Optional[str] = Field(description="Customer's email address", default=None)
        
        def answer_complete_func(question: str, customer_email: str = None) -> str:
            result = self.answer_customer_question(
                question=question,
                customer_email=customer_email,
                auto_create_ticket=True
            )
            response = result["answer"]
            if result["ticket_created"]:
                response += f"\n\n[Ticket Created: {result['ticket_number']}]"
            return response
        
        tools.append(StructuredTool.from_function(
            func=answer_complete_func,
            name="handle_customer_query",
            description=(
                "Complete customer support workflow: answers question, logs interaction, "
                "and creates ticket if needed. Use this for end-to-end customer query handling."
            ),
            args_schema=CustomerQuestionInput
        ))
        
        return tools
    
    def get_function_definitions(self) -> List[Dict]:
        """
        Get tool definitions for function-calling LLMs (OpenAI, Gemini, etc.)
        
        This method returns a list of function schemas that can be used with
        any function-calling compatible LLM (OpenAI, Gemini, Claude, etc.).
        Each function includes comprehensive descriptions, parameter types,
        and return type information.
        
        Returns:
            List[Dict]: A list of function definitions in OpenAI-compatible format.
                Each definition contains:
                - name (str): Unique function identifier
                - description (str): Detailed description of what the function does
                - parameters (Dict): JSON Schema for function parameters
                - returns (Dict): Description of the return value
        """
        return [
            {
                "name": "answer_faq",
                "description": (
                    "Answer customer frequently asked questions using the knowledge base. "
                    "This tool searches through company documentation, FAQs, and knowledge articles "
                    "to provide accurate, contextual answers. Use this as the PRIMARY tool for "
                    "answering customer questions about products, services, policies, and procedures. "
                    "Returns a natural language answer with source citations when available."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": (
                                "The customer's question in natural language. "
                                "Examples: 'How do I reset my password?', 'What is your refund policy?', "
                                "'How long does shipping take?'"
                            )
                        }
                    },
                    "required": ["question"]
                },
                "returns": {
                    "type": "object",
                    "description": (
                        "ToolResult containing: success (bool), answer (str), "
                        "sources (list of source documents used), documents_used (int)"
                    )
                }
            },
            {
                "name": "search_knowledge_base",
                "description": (
                    "Search the knowledge base for relevant documents without generating a synthesized answer. "
                    "Use this when you need to find specific information, retrieve raw document content, "
                    "or when you want to search before formulating a custom response. "
                    "Returns a list of matching documents with content snippets and relevance scores."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "The search query to find relevant documents. "
                                "Can be keywords, phrases, or natural language questions. "
                                "Examples: 'payment methods', 'account deletion process', 'shipping partners'"
                            )
                        },
                        "top_k": {
                            "type": "integer",
                            "description": (
                                "Number of top matching documents to return. "
                                "Higher values return more results but may include less relevant documents. "
                                "Range: 1-20. Default: 5"
                            ),
                            "default": 5,
                            "minimum": 1,
                            "maximum": 20
                        }
                    },
                    "required": ["query"]
                },
                "returns": {
                    "type": "array",
                    "description": (
                        "List of matching documents, each containing: "
                        "content (str), source (str), score (float 0-1)"
                    )
                }
            },
            {
                "name": "create_support_ticket",
                "description": (
                    "Create a new support ticket for issues that require human assistance or escalation. "
                    "Use this tool when: "
                    "(1) The customer has an urgent or critical issue, "
                    "(2) The knowledge base couldn't provide a confident answer, "
                    "(3) The customer explicitly requests to speak with a human agent, "
                    "(4) The issue requires manual intervention (refunds, account changes, etc.), "
                    "(5) There's a complex technical problem. "
                    "Returns the created ticket details including ticket number for tracking."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": (
                                "A brief, descriptive title summarizing the issue (max 100 chars). "
                                "Examples: 'Unable to login after password reset', 'Refund request for order #12345'"
                            ),
                            "maxLength": 100
                        },
                        "description": {
                            "type": "string",
                            "description": (
                                "Detailed description of the problem including: "
                                "what happened, steps taken, error messages, and any relevant context. "
                                "The more detail, the faster the resolution."
                            )
                        },
                        "priority": {
                            "type": "string",
                            "enum": ["low", "medium", "high", "critical"],
                            "description": (
                                "Priority level based on urgency and impact: "
                                "low = minor inconvenience, can wait; "
                                "medium = moderate impact, standard response time (default); "
                                "high = significant impact, needs prompt attention; "
                                "critical = service down, urgent business impact, immediate attention required"
                            ),
                            "default": "medium"
                        },
                        "customer_email": {
                            "type": "string",
                            "format": "email",
                            "description": (
                                "Customer's email address for ticket updates and communication. "
                                "If provided, the customer will receive ticket confirmation and status updates."
                            )
                        },
                        "category": {
                            "type": "string",
                            "enum": ["billing", "technical", "account", "product", "shipping", "general", "feedback"],
                            "description": (
                                "Issue category for proper routing: "
                                "billing = payments, invoices, refunds; "
                                "technical = bugs, errors, performance issues; "
                                "account = login, profile, settings; "
                                "product = questions about products/features; "
                                "shipping = delivery, tracking, returns; "
                                "general = other inquiries; "
                                "feedback = suggestions, complaints"
                            )
                        },
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Optional list of tags for additional categorization. "
                                "Examples: ['urgent', 'vip-customer', 'repeat-issue']"
                            )
                        }
                    },
                    "required": ["title", "description"]
                },
                "returns": {
                    "type": "object",
                    "description": (
                        "ToolResult containing: success (bool), ticket_id (str UUID), "
                        "ticket_number (str e.g., 'TKT-20231222-0001'), status (str), "
                        "priority (str), created_at (datetime ISO format)"
                    )
                }
            },
            {
                "name": "get_ticket_status",
                "description": (
                    "Retrieve the current status and full details of an existing support ticket. "
                    "Use this when a customer asks about their ticket status, wants updates, "
                    "or when you need to check ticket information before taking action. "
                    "Returns complete ticket details including history and comments."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_number": {
                            "type": "string",
                            "pattern": "^TKT-\\d{8}-\\d{4}$",
                            "description": (
                                "The unique ticket number in format TKT-YYYYMMDD-XXXX. "
                                "Example: 'TKT-20231222-0001'. "
                                "This is provided to customers when their ticket is created."
                            )
                        }
                    },
                    "required": ["ticket_number"]
                },
                "returns": {
                    "type": "object",
                    "description": (
                        "ToolResult containing full ticket object: ticket_number, title, "
                        "description, status, priority, category, customer_email, "
                        "created_at, updated_at, resolved_at (if resolved), comments (list)"
                    )
                }
            },
            {
                "name": "update_ticket_status",
                "description": (
                    "Update the status of an existing support ticket. "
                    "Use this to move a ticket through its lifecycle: "
                    "open -> in_progress -> pending_customer/resolved -> closed. "
                    "Typically used by agents, but AI can set to 'pending_customer' when waiting for info."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_id": {
                            "type": "string",
                            "format": "uuid",
                            "description": (
                                "The ticket's unique UUID (not the ticket_number). "
                                "Can be obtained from get_ticket_status response."
                            )
                        },
                        "status": {
                            "type": "string",
                            "enum": ["open", "in_progress", "pending_customer", "resolved", "closed"],
                            "description": (
                                "New status for the ticket: "
                                "open = new ticket, awaiting assignment; "
                                "in_progress = being actively worked on; "
                                "pending_customer = waiting for customer response/information; "
                                "resolved = issue has been addressed, awaiting confirmation; "
                                "closed = ticket fully resolved and closed"
                            )
                        }
                    },
                    "required": ["ticket_id", "status"]
                },
                "returns": {
                    "type": "object",
                    "description": "ToolResult containing: success (bool), updated ticket object with new status"
                }
            },
            {
                "name": "get_customer_history",
                "description": (
                    "Retrieve the complete interaction history for a customer including "
                    "previous queries, responses, and related tickets. "
                    "Use this to understand customer context, identify repeat issues, "
                    "provide personalized support, and avoid asking for information already provided. "
                    "Essential for providing excellent customer experience."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_email": {
                            "type": "string",
                            "format": "email",
                            "description": (
                                "Customer's email address to look up their history. "
                                "Must be the email associated with their account/previous interactions."
                            )
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of historical interactions to return. Default: 10",
                            "default": 10,
                            "minimum": 1,
                            "maximum": 50
                        }
                    },
                    "required": ["customer_email"]
                },
                "returns": {
                    "type": "object",
                    "description": (
                        "ToolResult containing: list of previous queries with timestamps, "
                        "responses provided, confidence scores, and any related ticket references"
                    )
                }
            },
            {
                "name": "handle_customer_query",
                "description": (
                    "Execute a complete end-to-end customer support workflow in one call. "
                    "This meta-tool: (1) searches the knowledge base, (2) generates an answer, "
                    "(3) classifies query priority, (4) logs the interaction, and "
                    "(5) automatically creates a support ticket if confidence is low or priority is high. "
                    "Use this for streamlined customer query handling when you want automatic escalation."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": (
                                "The customer's question or issue description in natural language. "
                                "Be as detailed as possible for better responses."
                            )
                        },
                        "customer_email": {
                            "type": "string",
                            "format": "email",
                            "description": (
                                "Customer's email address (optional but recommended). "
                                "If provided, enables: interaction logging, ticket creation with email, "
                                "and access to customer history for context."
                            )
                        }
                    },
                    "required": ["question"]
                },
                "returns": {
                    "type": "object",
                    "description": (
                        "Comprehensive result containing: answer (str), sources (list), "
                        "confidence (float 0-1), priority (str), query_logged (bool), "
                        "ticket_created (bool), ticket_number (str if ticket was created), "
                        "needs_human (bool indicating if escalation is recommended)"
                    )
                }
            },
            {
                "name": "view_my_tickets",
                "description": (
                    "Retrieve all support tickets associated with a specific customer. "
                    "Use this when a customer wants to: view their ticket history, "
                    "check status of multiple tickets, or get an overview of their support interactions. "
                    "Returns a formatted list of all tickets with their current status."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_email": {
                            "type": "string",
                            "format": "email",
                            "description": (
                                "Customer's email address to retrieve their tickets. "
                                "Must match the email used when tickets were created."
                            )
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of tickets to return. Default: 10",
                            "default": 10,
                            "minimum": 1,
                            "maximum": 50
                        }
                    },
                    "required": ["customer_email"]
                },
                "returns": {
                    "type": "object",
                    "description": (
                        "ToolResult containing: formatted list of tickets with ticket_number, "
                        "title, status, priority, created_at, and resolved_at (if applicable)"
                    )
                }
            }
        ]
    
    def execute_function(self, function_name: str, arguments: Dict) -> ToolResult:

        function_map = {
            "answer_faq": lambda args: self.rag_tools.answer_faq(args["question"]),
            "search_knowledge_base": lambda args: self.rag_tools.search_knowledge_base(
                args["query"], args.get("top_k", 5)
            ),
            "create_support_ticket": lambda args: self.ticket_tools.create_ticket(**args),
            "get_ticket_status": lambda args: self.ticket_tools.get_ticket(
                ticket_number=args.get("ticket_number")
            ),
            "update_ticket_status": lambda args: self.ticket_tools.update_ticket_status(
                args["ticket_id"], args["status"]
            ),
            "get_customer_history": lambda args: self.query_tools.get_customer_history(
                args["customer_email"], limit=args.get("limit", 10)
            ),
            "handle_customer_query": lambda args: ToolResult(
                success=True,
                data=self.answer_customer_question(
                    args["question"],
                    args.get("customer_email")
                ),
                message="Query handled"
            ),
            "view_my_tickets": lambda args: self.ticket_tools.get_customer_tickets(
                args["customer_email"], limit=args.get("limit", 10)
            )
        }
        
        if function_name not in function_map:
            return ToolResult(
                success=False,
                data=None,
                message=f"Unknown function: {function_name}",
                error=f"Function '{function_name}' not found. Valid functions: {list(function_map.keys())}"
            )
        
        try:
            return function_map[function_name](arguments)
        except KeyError as e:
            logger.error(f"Missing required argument: {e}")
            return ToolResult(
                success=False,
                data=None,
                message=f"Missing required argument for {function_name}",
                error=f"Missing argument: {e}"
            )
        except Exception as e:
            logger.error(f"Function execution failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message=f"Failed to execute {function_name}",
                error=str(e)
            )

# Convenience Functions
def get_all_tools(rag_service=None,db_client=None) -> List:
    """
    Get all customer support tools for LangChain.
    This is the easiest way to get started.
    """
    toolkit = CustomerSupportToolkit(rag_service, db_client)
    return toolkit.get_langchain_tools()

def get_toolkit(rag_service=None,db_client=None,auto_ticket_threshold: float = 0.5,auto_log_queries: bool = True) -> CustomerSupportToolkit:
    """
    Get a configured CustomerSupportToolkit instance.
    """
    return CustomerSupportToolkit(
        rag_service=rag_service,
        db_client=db_client,
        auto_ticket_threshold=auto_ticket_threshold,
        auto_log_queries=auto_log_queries
    )
