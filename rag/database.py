import os
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum
from dataclasses import dataclass
from functools import lru_cache
from supabase import create_client, Client
from dotenv import load_dotenv
load_dotenv()
logger = logging.getLogger(__name__)

class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class TicketStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    PENDING_CUSTOMER = "pending_customer"
    RESOLVED = "resolved"
    CLOSED = "closed"

@dataclass
class SupabaseConfig:
    url: str
    anon_key: str
    service_role_key: Optional[str] = None
    
    @classmethod
    def from_env(cls) -> "SupabaseConfig":
        """Load configuration from environment variables"""
        url = os.getenv("SUPABASE_URL")
        anon_key = os.getenv("SUPABASE_ANON_KEY")
        service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        
        if not url or not anon_key:
            raise ValueError(
                "SUPABASE_URL and SUPABASE_ANON_KEY must be set in environment variables. "
                "Get these from your Supabase project settings -> API"
            )
        
        return cls(url=url, anon_key=anon_key, service_role_key=service_role_key)

class CustomerDB:
    def __init__(self, client: Client):
        self._client = client
        self._table = "customers"
    
    def create(self,email: str,name: Optional[str] = None,phone: Optional[str] = None,metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:

        data = {"email": email}
        if name:
            data["name"] = name
        if phone:
            data["phone"] = phone
        if metadata:
            data["metadata"] = metadata
            
        result = self._client.table(self._table).insert(data).execute()
        logger.info(f"Created customer: {email}")
        return result.data[0] if result.data else None
    
    def get_by_id(self, customer_id: str) -> Optional[Dict[str, Any]]:
        result = self._client.table(self._table).select("*").eq("id", customer_id).execute()
        return result.data[0] if result.data else None
    
    def get_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        result = self._client.table(self._table).select("*").eq("email", email).execute()
        return result.data[0] if result.data else None
    
    def get_or_create(self,email: str,name: Optional[str] = None,phone: Optional[str] = None) -> Dict[str, Any]:
        existing = self.get_by_email(email)
        if existing:
            return existing
        return self.create(email=email, name=name, phone=phone)
    
    def update(self, customer_id: str, **kwargs) -> Optional[Dict[str, Any]]:
        result = self._client.table(self._table).update(kwargs).eq("id", customer_id).execute()
        return result.data[0] if result.data else None
    
    def list_all(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .select("*")
            .order("created_at", desc=True)
            .range(offset, offset + limit - 1)
            .execute()
        )
        return result.data or []

class QueryDB:

    def __init__(self, client: Client):
        self._client = client
        self._table = "customer_queries"
    
    def create(self,query_text: str,customer_id: Optional[str] = None,response_text: Optional[str] = None,confidence_score: Optional[float] = None,sources: Optional[List[Dict[str, Any]]] = None,priority: Priority = Priority.LOW,category: Optional[str] = None,resolved: bool = False) -> Dict[str, Any]:

        data = {
            "query_text": query_text,
            "priority": priority.value if isinstance(priority, Priority) else priority,
            "resolved": resolved
        }
        
        if customer_id:
            data["customer_id"] = customer_id
        if response_text:
            data["response_text"] = response_text
        if confidence_score is not None:
            data["confidence_score"] = confidence_score
        if sources:
            data["sources"] = sources
        if category:
            data["category"] = category
            
        result = self._client.table(self._table).insert(data).execute()
        logger.info(f"Logged query: {query_text[:50]}... (priority: {priority})")
        return result.data[0] if result.data else None
    
    def get_by_id(self, query_id: str) -> Optional[Dict[str, Any]]:
        result = self._client.table(self._table).select("*").eq("id", query_id).execute()
        return result.data[0] if result.data else None
    
    def list_by_customer(self,customer_id: str,limit: int = 50) -> List[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .select("*")
            .eq("customer_id", customer_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return result.data or []
    
    def list_by_priority(self,priority: Priority,resolved: Optional[bool] = None,limit: int = 100) -> List[Dict[str, Any]]:
        query = (
            self._client.table(self._table)
            .select("*")
            .eq("priority", priority.value)
        )
        
        if resolved is not None:
            query = query.eq("resolved", resolved)
            
        result = query.order("created_at", desc=True).limit(limit).execute()
        return result.data or []
    
    def list_unresolved_high_priority(self, limit: int = 100) -> List[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .select("*")
            .eq("resolved", False)
            .in_("priority", ["high", "critical"])
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return result.data or []
    
    def mark_resolved(self, query_id: str) -> Optional[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .update({"resolved": True, "resolved_at": datetime.utcnow().isoformat()})
            .eq("id", query_id)
            .execute()
        )
        return result.data[0] if result.data else None
    
    def update_response(self,query_id: str,response_text: str,confidence_score: Optional[float] = None,sources: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
        data = {"response_text": response_text}
        if confidence_score is not None:
            data["confidence_score"] = confidence_score
        if sources:
            data["sources"] = sources
            
        result = self._client.table(self._table).update(data).eq("id", query_id).execute()
        return result.data[0] if result.data else None

class TicketDB:
    def __init__(self, client: Client):
        self._client = client
        self._table = "support_tickets"
    
    def create(self,title: str,description: str,priority: Priority,customer_id: Optional[str] = None,query_id: Optional[str] = None,category: Optional[str] = None,assigned_to: Optional[str] = None,tags: Optional[List[str]] = None) -> Dict[str, Any]:
        data = {
            "title": title,
            "description": description,
            "priority": priority.value if isinstance(priority, Priority) else priority,
            "status": TicketStatus.OPEN.value
        }
        
        if customer_id:
            data["customer_id"] = customer_id
        if query_id:
            data["query_id"] = query_id
        if category:
            data["category"] = category
        if assigned_to:
            data["assigned_to"] = assigned_to
        if tags:
            data["tags"] = tags
            
        result = self._client.table(self._table).insert(data).execute()
        
        if result.data:
            ticket = result.data[0]
            logger.info(f"Created ticket: {ticket.get('ticket_number')} - {title}")
            return ticket
        return None
    
    def get_by_id(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        result = self._client.table(self._table).select("*").eq("id", ticket_id).execute()
        return result.data[0] if result.data else None
    
    def get_by_ticket_number(self, ticket_number: str) -> Optional[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .select("*")
            .eq("ticket_number", ticket_number)
            .execute()
        )
        return result.data[0] if result.data else None
    
    def list_by_status(self,status: TicketStatus,limit: int = 100) -> List[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .select("*")
            .eq("status", status.value)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return result.data or []
    
    def list_open_tickets(self, limit: int = 100) -> List[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .select("*")
            .in_("status", ["open", "in_progress", "pending_customer"])
            .order("priority", desc=True)  # Critical first
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return result.data or []
    
    def list_by_customer(self,customer_id: str,limit: int = 50) -> List[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .select("*")
            .eq("customer_id", customer_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return result.data or []
    
    def update_status(self,ticket_id: str,status: TicketStatus) -> Optional[Dict[str, Any]]:
        data = {"status": status.value}

        if status in [TicketStatus.RESOLVED, TicketStatus.CLOSED]:
            data["resolved_at"] = datetime.utcnow().isoformat()
            
        result = self._client.table(self._table).update(data).eq("id", ticket_id).execute()
        
        if result.data:
            logger.info(f"Ticket {ticket_id} status updated to: {status.value}")
        return result.data[0] if result.data else None
    
    def assign(self, ticket_id: str, assigned_to: str) -> Optional[Dict[str, Any]]:
        result = (
            self._client.table(self._table)
            .update({"assigned_to": assigned_to, "status": TicketStatus.IN_PROGRESS.value})
            .eq("id", ticket_id)
            .execute()
        )
        return result.data[0] if result.data else None
    
    def add_comment(self,ticket_id: str,author: str,comment_text: str,is_internal: bool = False) -> Dict[str, Any]:
        result = (
            self._client.table("ticket_comments")
            .insert({
                "ticket_id": ticket_id,
                "author": author,
                "comment_text": comment_text,
                "is_internal": is_internal
            })
            .execute()
        )
        return result.data[0] if result.data else None
    
    def get_comments(self, ticket_id: str) -> List[Dict[str, Any]]:
        result = (
            self._client.table("ticket_comments")
            .select("*")
            .eq("ticket_id", ticket_id)
            .order("created_at", desc=False)
            .execute()
        )
        return result.data or []

class SupabaseClient:

    _instance: Optional["SupabaseClient"] = None
    
    def __new__(cls, config: Optional[SupabaseConfig] = None):
        """Singleton pattern for database client"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, config: Optional[SupabaseConfig] = None):
        if self._initialized:
            return
            
        config = config or SupabaseConfig.from_env()
        
        key = config.service_role_key or config.anon_key
        
        self._client: Client = create_client(config.url, key)
        self._customers = CustomerDB(self._client)
        self._queries = QueryDB(self._client)
        self._tickets = TicketDB(self._client)
        self._initialized = True
        logger.info("Supabase client initialized successfully")
    
    @property
    def customers(self) -> CustomerDB:
        return self._customers
    
    @property
    def queries(self) -> QueryDB:
        return self._queries
    
    @property
    def tickets(self) -> TicketDB:
        return self._tickets
    
    @property
    def raw_client(self) -> Client:
        return self._client

# Convenience function to get database instance
@lru_cache(maxsize=1)
def get_db() -> SupabaseClient:
    return SupabaseClient()

# Helper functions for the RAG integration
def should_create_ticket(priority: str,confidence_score: Optional[float] = None,confidence_threshold: float = 0.5) -> bool:

    if priority in [Priority.HIGH.value, Priority.CRITICAL.value, "high", "critical"]:
        return True
    
    if confidence_score is not None and confidence_score < confidence_threshold:
        return True
    
    return False

def classify_query_priority(query_text: str,keywords_critical: Optional[List[str]] = None,keywords_high: Optional[List[str]] = None) -> Priority:
    query_lower = query_text.lower()
    
    # Default critical keywords
    critical = keywords_critical or [
        "urgent", "emergency", "critical", "asap", "immediately",
        "security breach", "data leak", "hacked", "fraud",
        "legal action", "lawsuit", "sue"
    ]
    
    # Default high priority keywords
    high = keywords_high or [
        "important", "priority", "frustrated", "angry", "disappointed",
        "broken", "not working", "failed", "error", "bug",
        "refund", "cancel subscription", "money back"
    ]
    
    for keyword in critical:
        if keyword in query_lower:
            return Priority.CRITICAL
    
    for keyword in high:
        if keyword in query_lower:
            return Priority.HIGH
    
    return Priority.LOW
