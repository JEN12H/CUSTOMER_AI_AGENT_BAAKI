"""
Customer Support AI Agent - REST API Endpoints

This module provides FastAPI endpoints for the Customer Support AI Agent.
You can use these endpoints to integrate the agent into any application.

Usage:
    # Start the server
    python -m rag.api
    
    # Or with uvicorn
    uvicorn rag.api:app --reload --port 8000

Endpoints:
    POST /chat              - Send a message to the agent
    POST /tickets           - Create a ticket directly
    GET  /tickets/{id}      - Get ticket details
    GET  /tickets           - List open tickets
    GET  /health            - Health check
    POST /session/reset     - Reset conversation session
    GET  /session/status    - Get session status
"""

import logging
from typing import Any, Dict, List, Optional
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ============================================
# Request/Response Models
# ============================================

class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str = Field(..., description="Customer's message/query", min_length=1)
    customer_email: Optional[str] = Field(None, description="Customer's email for tracking")
    session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "My payment failed and I need help!",
                "customer_email": "user@example.com"
            }
        }


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    answer: str = Field(..., description="Agent's response")
    ticket_created: bool = Field(False, description="Whether a ticket was created")
    ticket_number: Optional[str] = Field(None, description="Ticket number if created")
    priority: str = Field("medium", description="Query priority")
    confidence: float = Field(1.0, description="Response confidence score")
    tools_used: List[str] = Field(default_factory=list, description="Tools used by agent")
    sources: List[Dict] = Field(default_factory=list, description="Knowledge base sources used")
    session_id: Optional[str] = Field(None, description="Session ID for follow-up")
    
    class Config:
        json_schema_extra = {
            "example": {
                "answer": "I understand you're having payment issues. I've created a support ticket for you.",
                "ticket_created": True,
                "ticket_number": "TKT-20231223-0001",
                "priority": "high",
                "confidence": 0.6,
                "tools_used": ["answer_faq", "create_support_ticket"],
                "sources": []
            }
        }


class CreateTicketRequest(BaseModel):
    """Request model for creating a ticket directly."""
    title: str = Field(..., description="Ticket title", min_length=1)
    description: str = Field(..., description="Detailed description", min_length=1)
    priority: str = Field("medium", description="Priority: low, medium, high, critical")
    customer_email: Optional[str] = Field(None, description="Customer's email")
    category: Optional[str] = Field(None, description="Issue category")
    tags: Optional[List[str]] = Field(None, description="Optional tags")
    
    class Config:
        json_schema_extra = {
            "example": {
                "title": "Payment not processing",
                "description": "Customer reports payment failed multiple times",
                "priority": "high",
                "customer_email": "user@example.com",
                "category": "billing"
            }
        }


class TicketResponse(BaseModel):
    """Response model for ticket operations."""
    success: bool
    ticket_id: Optional[str] = None
    ticket_number: Optional[str] = None
    status: Optional[str] = None
    priority: Optional[str] = None
    created_at: Optional[str] = None
    message: str


class TicketListResponse(BaseModel):
    """Response model for listing tickets."""
    success: bool
    count: int
    tickets: List[Dict]


class SessionStatusResponse(BaseModel):
    """Response model for session status."""
    session_id: str
    messages_count: int
    customer_email: Optional[str]
    tickets_created: List[str]
    tickets_count: int


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    timestamp: str
    version: str
    llm_provider: str
    llm_model: str


# ============================================
# Agent Session Manager
# ============================================

class AgentSessionManager:
    """
    Manages agent sessions for multi-turn conversations.
    In production, you'd want to use Redis or a database.
    """
    
    def __init__(self):
        self._sessions: Dict[str, Any] = {}
        self._default_agent = None
    
    def get_or_create_agent(self, session_id: Optional[str] = None):
        """Get an existing agent session or create a new one."""
        from .customer_agent import CustomerAgent, AgentConfig
        
        if session_id and session_id in self._sessions:
            return self._sessions[session_id], session_id
        
        # Create new session
        import uuid
        new_session_id = session_id or str(uuid.uuid4())
        
        config = AgentConfig(
            llm_provider="ollama",
            llm_model="llama3.2",
            auto_create_tickets=True
        )
        agent = CustomerAgent(config=config)
        
        self._sessions[new_session_id] = agent
        return agent, new_session_id
    
    def reset_session(self, session_id: str) -> bool:
        """Reset a session."""
        if session_id in self._sessions:
            self._sessions[session_id].reset_session()
            return True
        return False
    
    def get_session_status(self, session_id: str) -> Optional[Dict]:
        """Get session status."""
        if session_id in self._sessions:
            return self._sessions[session_id].get_session_summary()
        return None
    
    def cleanup_old_sessions(self, max_age_hours: int = 24):
        """Clean up old sessions. Call periodically."""
        # In a real implementation, track session timestamps
        pass


# Global session manager
session_manager = AgentSessionManager()


# ============================================
# FastAPI App
# ============================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for the FastAPI app."""
    logger.info("🚀 Customer Support AI Agent API starting up...")
    yield
    logger.info("👋 Customer Support AI Agent API shutting down...")


app = FastAPI(
    title="Customer Support AI Agent API",
    description="""
    REST API for the autonomous Customer Support AI Agent.
    
    This API allows you to:
    - Chat with the AI agent for customer support
    - Automatically create tickets for urgent issues
    - Manage support tickets directly
    - Track conversation sessions
    
    The agent uses Ollama with llama3.2 for natural language understanding.
    """,
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# Endpoints
# ============================================

@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Customer Support AI Agent API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Check API health and agent status."""
    from .customer_agent import AgentConfig
    config = AgentConfig()
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="1.0.0",
        llm_provider=config.llm_provider,
        llm_model=config.llm_model
    )


@app.post("/chat", response_model=ChatResponse, tags=["Agent"])
async def chat(request: ChatRequest):
    """
    Send a message to the AI agent.
    
    The agent will:
    1. Understand your query
    2. Search the knowledge base for answers
    3. Create tickets automatically for urgent issues
    4. Return a helpful response
    
    Use the session_id to maintain conversation context across requests.
    """
    try:
        # Get or create agent session
        agent, session_id = session_manager.get_or_create_agent(request.session_id)
        
        # Handle the query
        response = agent.handle_query(
            query=request.message,
            customer_email=request.customer_email
        )
        
        return ChatResponse(
            answer=response.answer,
            ticket_created=response.ticket_created,
            ticket_number=response.ticket_number,
            priority=response.priority,
            confidence=response.confidence,
            tools_used=response.tools_used,
            sources=response.sources,
            session_id=session_id
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tickets", response_model=TicketResponse, tags=["Tickets"])
async def create_ticket(request: CreateTicketRequest):
    """
    Create a support ticket directly.
    
    Use this endpoint when you want to create a ticket without
    going through the AI agent chat flow.
    """
    try:
        from .agent_tools import TicketTools
        
        ticket_tools = TicketTools()
        result = ticket_tools.create_ticket(
            title=request.title,
            description=request.description,
            priority=request.priority,
            customer_email=request.customer_email,
            category=request.category,
            tags=request.tags
        )
        
        if result.success:
            return TicketResponse(
                success=True,
                ticket_id=result.data.get("ticket_id"),
                ticket_number=result.data.get("ticket_number"),
                status=result.data.get("status"),
                priority=result.data.get("priority"),
                created_at=result.data.get("created_at"),
                message=result.message
            )
        else:
            raise HTTPException(status_code=400, detail=result.error)
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Create ticket error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tickets/{ticket_number}", response_model=TicketResponse, tags=["Tickets"])
async def get_ticket(
    ticket_number: str,
    customer_email: str = Query(..., description="Your email address for verification")
):
    """
    Get details of a specific ticket by ticket number.
    
    🔒 **Authentication Required**: You must provide your email address.
    The ticket will only be shown if it belongs to your email.
    
    Ticket numbers are in format: TKT-YYYYMMDD-XXXX
    """
    try:
        from .agent_tools import TicketTools
        from .database import get_db
        
        ticket_tools = TicketTools()
        result = ticket_tools.get_ticket(ticket_number=ticket_number)
        
        if not result.success:
            raise HTTPException(status_code=404, detail="Ticket not found")
        
        ticket = result.data
        
        # 🔒 SECURITY: Verify the ticket belongs to this customer
        db = get_db()
        ticket_customer_id = ticket.get("customer_id")
        
        if ticket_customer_id:
            # Get the customer associated with this ticket
            customer = db.customers.get_by_id(ticket_customer_id)
            
            if customer and customer.get("email", "").lower() != customer_email.lower():
                # Ticket exists but doesn't belong to this customer
                raise HTTPException(
                    status_code=403, 
                    detail="Access denied. This ticket does not belong to your account."
                )
        else:
            # Ticket has no customer - check if email was used during creation
            # For extra security, we deny access if no customer is linked
            raise HTTPException(
                status_code=403,
                detail="Access denied. Cannot verify ticket ownership."
            )
        
        return TicketResponse(
            success=True,
            ticket_id=ticket.get("id"),
            ticket_number=ticket.get("ticket_number"),
            status=ticket.get("status"),
            priority=ticket.get("priority"),
            created_at=ticket.get("created_at"),
            message=f"✅ Verified! Found your ticket: {ticket_number}"
        )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get ticket error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tickets", response_model=TicketListResponse, tags=["Tickets"])
async def list_tickets(
    customer_email: str = Query(..., description="Your email address (REQUIRED for security)"),
    limit: int = Query(10, ge=1, le=100, description="Maximum tickets to return")
):
    """
    List YOUR support tickets.
    
    🔒 **Authentication Required**: You can only view tickets linked to your email.
    
    This endpoint will return only tickets that belong to the provided email address.
    """
    try:
        from .agent_tools import TicketTools
        
        ticket_tools = TicketTools()
        
        # 🔒 SECURITY: Only return tickets for the authenticated customer
        result = ticket_tools.get_customer_tickets(customer_email, limit=limit)
        
        if not result.success:
            return TicketListResponse(
                success=True,
                count=0,
                tickets=[]
            )
        
        return TicketListResponse(
            success=True,
            count=len(result.data) if result.data else 0,
            tickets=result.data if result.data else []
        )
        
    except Exception as e:
        logger.error(f"List tickets error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/session/reset", tags=["Session"])
async def reset_session(session_id: str = Query(..., description="Session ID to reset")):
    """
    Reset a conversation session.
    
    This clears the conversation history for the specified session.
    """
    success = session_manager.reset_session(session_id)
    
    if success:
        return {"success": True, "message": f"Session {session_id} reset successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@app.get("/session/status", response_model=SessionStatusResponse, tags=["Session"])
async def get_session_status(session_id: str = Query(..., description="Session ID")):
    """
    Get the status of a conversation session.
    
    Returns information about the session including message count and tickets created.
    """
    status = session_manager.get_session_status(session_id)
    
    if status:
        return SessionStatusResponse(
            session_id=session_id,
            messages_count=status["messages_count"],
            customer_email=status["customer_email"],
            tickets_created=status["tickets_created"],
            tickets_count=status["tickets_count"]
        )
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@app.post("/knowledge/query", tags=["Knowledge Base"])
async def query_knowledge_base(
    question: str = Query(..., description="Question to search for"),
    top_k: int = Query(5, ge=1, le=20, description="Number of results")
):
    """
    Query the knowledge base directly without agent processing.
    
    Returns relevant documents from the FAQ/knowledge base.
    """
    try:
        from .agent_tools import RAGTools
        
        rag_tools = RAGTools()
        result = rag_tools.search_knowledge_base(question, top_k=top_k)
        
        return {
            "success": result.success,
            "results": result.data,
            "message": result.message
        }
        
    except Exception as e:
        logger.error(f"Knowledge query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/knowledge/answer", tags=["Knowledge Base"])
async def answer_from_knowledge_base(
    question: str = Query(..., description="Question to answer")
):
    """
    Get an answer from the knowledge base without ticket creation.
    
    This uses the RAG system to answer questions but doesn't
    create tickets or track conversations.
    """
    try:
        from .agent_tools import RAGTools
        
        rag_tools = RAGTools()
        result = rag_tools.answer_faq(question)
        
        return {
            "success": result.success,
            "answer": result.data.get("answer") if result.data else None,
            "sources": result.data.get("sources") if result.data else [],
            "message": result.message
        }
        
    except Exception as e:
        logger.error(f"Knowledge answer error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# Run Server
# ============================================

def run_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Run the API server."""
    import uvicorn
    
    print("=" * 60)
    print("🤖 Customer Support AI Agent API")
    print("=" * 60)
    print(f"\n📍 Server: http://{host}:{port}")
    print(f"📚 Docs:   http://{host}:{port}/docs")
    print(f"🔍 ReDoc:  http://{host}:{port}/redoc")
    print("\n" + "=" * 60)
    
    uvicorn.run(
        "rag.api:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Customer Support AI Agent API")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    args = parser.parse_args()
    run_server(args.host, args.port, args.reload)
