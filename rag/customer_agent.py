"""
Customer Support AI Agent - Autonomous Ticket Handler

This module implements a fully autonomous AI Agent that:
1. Understands customer queries using natural language
2. Searches the knowledge base for answers
3. Automatically creates tickets for issues that need human attention
4. Tracks all interactions in the database

The agent uses function calling to interact with the tools, making it
capable of deciding when to create tickets automatically.

Usage:
    from rag.customer_agent import CustomerAgent
    
    agent = CustomerAgent()
    response = agent.handle_query(
        "My payment failed and I need a refund!",
        customer_email="user@example.com"
    )
    print(response)
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


# ============================================
# Agent Configuration
# ============================================

@dataclass
class AgentConfig:
    """Configuration for the Customer Support Agent."""
    
    # LLM Settings
    llm_provider: str = "ollama"  # ollama, groq, openai
    llm_model: str = "llama3.2"  # or phi, mistral, etc.
    temperature: float = 0.3
    max_tokens: int = 2048
    
    # Agent Behavior
    max_tool_calls: int = 5  # Maximum tools agent can call per query
    auto_create_tickets: bool = True  # Auto-create tickets for urgent issues
    confidence_threshold: float = 0.5  # Below this, create a ticket
    
    # Ticket Settings
    escalation_keywords: List[str] = field(default_factory=lambda: [
        "urgent", "emergency", "critical", "broken", "not working",
        "refund", "cancel", "legal", "lawsuit", "fraud", "stolen",
        "hacked", "security", "breach", "money", "charge", "charged wrongly",
        "manager", "supervisor", "human", "person", "agent"
    ])
    
    # API Keys (loaded from env if not provided)
    groq_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    ollama_base_url: str = "http://localhost:11434"


class AgentState(Enum):
    """Agent conversation states."""
    GREETING = "greeting"
    UNDERSTANDING = "understanding"
    SEARCHING = "searching"
    ANSWERING = "answering"
    CREATING_TICKET = "creating_ticket"
    ESCALATING = "escalating"
    COMPLETE = "complete"


# ============================================
# Agent Response Models
# ============================================

@dataclass
class AgentResponse:
    """Response from the AI Agent."""
    
    answer: str
    state: AgentState
    tools_used: List[str] = field(default_factory=list)
    ticket_created: bool = False
    ticket_number: Optional[str] = None
    priority: str = "medium"
    confidence: float = 1.0
    sources: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "answer": self.answer,
            "state": self.state.value,
            "tools_used": self.tools_used,
            "ticket_created": self.ticket_created,
            "ticket_number": self.ticket_number,
            "priority": self.priority,
            "confidence": self.confidence,
            "sources": self.sources,
            "metadata": self.metadata
        }
    
    def __str__(self) -> str:
        output = self.answer
        if self.ticket_created:
            output += f"\n\n📋 Ticket Created: {self.ticket_number}"
        return output


# ============================================
# LLM Providers
# ============================================

class BaseLLM(ABC):
    """Base class for LLM providers."""
    
    @abstractmethod
    def generate(
        self, 
        messages: List[Dict], 
        functions: Optional[List[Dict]] = None
    ) -> Dict:
        """Generate a response from the LLM."""
        pass


class GroqLLM(BaseLLM):
    """Groq LLM provider with function calling support."""
    
    def __init__(self, api_key: str, model: str, temperature: float = 0.3):
        try:
            from groq import Groq
        except ImportError:
            raise ImportError("Install groq: pip install groq")
        
        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
    
    def generate(
        self, 
        messages: List[Dict], 
        functions: Optional[List[Dict]] = None
    ) -> Dict:
        """Generate response with optional function calling."""
        
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 2048
        }
        
        if functions:
            kwargs["tools"] = [
                {"type": "function", "function": f} for f in functions
            ]
            kwargs["tool_choice"] = "auto"
        
        response = self.client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        
        result = {
            "content": message.content,
            "function_calls": []
        }
        
        if hasattr(message, 'tool_calls') and message.tool_calls:
            for tool_call in message.tool_calls:
                result["function_calls"].append({
                    "name": tool_call.function.name,
                    "arguments": json.loads(tool_call.function.arguments)
                })
        
        return result


class OllamaLLM(BaseLLM):
    """Ollama LLM provider with function calling support."""
    
    def __init__(self, base_url: str, model: str, temperature: float = 0.3):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
    
    def generate(
        self, 
        messages: List[Dict], 
        functions: Optional[List[Dict]] = None
    ) -> Dict:
        """Generate response - parses function calls from text."""
        import requests
        
        # Add function context to system message if functions provided
        if functions:
            func_context = self._build_function_prompt(functions)
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] += f"\n\n{func_context}"
            else:
                messages.insert(0, {"role": "system", "content": func_context})
        
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.temperature
                }
            }
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
        
        # Parse function calls from response
        result = {
            "content": content,
            "function_calls": self._parse_function_calls(content)
        }
        
        return result
    
    def _build_function_prompt(self, functions: List[Dict]) -> str:
        """Build a prompt explaining available functions."""
        prompt = """You have access to the following functions. To call a function, respond with:
FUNCTION_CALL: function_name
ARGUMENTS: {"arg1": "value1", "arg2": "value2"}

Available functions:
"""
        for func in functions:
            prompt += f"\n- {func['name']}: {func['description']}"
            if "parameters" in func:
                params = func["parameters"].get("properties", {})
                required = func["parameters"].get("required", [])
                prompt += f"\n  Parameters: {list(params.keys())}"
                prompt += f"\n  Required: {required}"
        
        return prompt
    
    def _parse_function_calls(self, content: str) -> List[Dict]:
        """Parse function calls from LLM response."""
        calls = []
        
        # Look for FUNCTION_CALL pattern
        pattern = r'FUNCTION_CALL:\s*(\w+)\s*\nARGUMENTS:\s*({[^}]+})'
        matches = re.findall(pattern, content, re.IGNORECASE)
        
        for name, args_str in matches:
            try:
                args = json.loads(args_str)
                calls.append({"name": name, "arguments": args})
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse function arguments: {args_str}")
        
        return calls


def get_llm(config: AgentConfig) -> BaseLLM:
    """Factory function to get the appropriate LLM."""
    import os
    
    if config.llm_provider == "groq":
        api_key = config.groq_api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment")
        return GroqLLM(api_key, config.llm_model, config.temperature)
    
    elif config.llm_provider == "ollama":
        return OllamaLLM(config.ollama_base_url, config.llm_model, config.temperature)
    
    else:
        raise ValueError(f"Unsupported LLM provider: {config.llm_provider}")


# ============================================
# Customer Support Agent
# ============================================

class CustomerAgent:
    """
    Autonomous Customer Support AI Agent.
    
    This agent can:
    1. Understand and classify customer queries
    2. Search knowledge base for answers
    3. Automatically create tickets for urgent issues
    4. Escalate to humans when needed
    5. Track all interactions
    
    Usage:
        agent = CustomerAgent()
        
        # Handle a customer query
        response = agent.handle_query(
            "My payment didn't go through!",
            customer_email="user@example.com"
        )
        
        print(response.answer)
        if response.ticket_created:
            print(f"Ticket: {response.ticket_number}")
    """
    
    SYSTEM_PROMPT = """You are a friendly and professional customer support AI agent.

Your job is to help customers by:
1. Answering their questions from the knowledge base
2. Creating support tickets when needed
3. Helping customers check ticket status
4. Being empathetic and helpful

IMPORTANT RULES:
- ALWAYS try to answer from the knowledge base first using the answer_faq function
- Create a ticket AUTOMATICALLY if:
  * Customer mentions money, billing, refunds, or payment issues
  * Customer requests to speak to a human
  * Customer uses urgent/emergency language
  * The knowledge base doesn't have an answer
  * Customer is frustrated or angry
- Be concise but friendly
- Never make up information - if you don't know, say so and create a ticket
- Always acknowledge the customer's concern before providing solutions

TICKET STATUS QUERIES - VERY IMPORTANT:
When a customer asks about ticket status, tracking, or wants to check their ticket:
1. If they provide a ticket number (like TKT-XXXXXXXX-XXXX), use get_ticket_status with that number
2. If they DON'T provide a ticket number, ASK them for it politely:
   "I'd be happy to help you check your ticket status! Could you please provide:
   📋 Your ticket number (e.g., TKT-20251223-0001)
   📧 Your email address for verification"
3. If they provide email but no ticket number, use view_my_tickets to show all their tickets
4. ALWAYS verify with email before showing ticket details (for security)

Example good responses for ticket queries:
- "What's my ticket status?" → "I'd be happy to help! Please provide your ticket number and email."
- "Check ticket TKT-20251223-0001" → Use get_ticket_status function
- "Show my tickets" → Ask for email, then use view_my_tickets

When creating tickets:
- Use descriptive titles
- Include all relevant details in the description
- Set appropriate priority (critical for billing/security, high for urgent issues)
- Always include the customer's email if provided

After handling a query, always provide a summary of what you did."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        toolkit=None
    ):
        """
        Initialize the Customer Support Agent.
        
        Args:
            config: Agent configuration
            toolkit: CustomerSupportToolkit instance (created if not provided)
        """
        self.config = config or AgentConfig()
        self.llm = get_llm(self.config)
        
        # Initialize toolkit
        if toolkit is None:
            from .agent_tools import CustomerSupportToolkit
            self._toolkit = CustomerSupportToolkit(
                auto_ticket_threshold=self.config.confidence_threshold,
                auto_log_queries=True
            )
        else:
            self._toolkit = toolkit
        
        # Conversation history for multi-turn support
        self.conversation_history: List[Dict] = []
        
        # Current session info
        self.current_customer_email: Optional[str] = None
        self.session_tickets: List[str] = []
    
    @property
    def toolkit(self):
        """Get the customer support toolkit."""
        return self._toolkit
    
    @property
    def functions(self) -> List[Dict]:
        """Get function definitions for the LLM."""
        return self._toolkit.get_function_definitions()
    
    def _should_create_ticket(self, query: str) -> bool:
        """Check if the query should automatically create a ticket."""
        query_lower = query.lower()
        
        for keyword in self.config.escalation_keywords:
            if keyword.lower() in query_lower:
                return True
        
        return False
    
    def _classify_priority(self, query: str) -> str:
        """Classify the priority of a query."""
        query_lower = query.lower()
        
        # Critical keywords
        critical = ["fraud", "stolen", "hacked", "security", "breach", "legal"]
        if any(word in query_lower for word in critical):
            return "critical"
        
        # High priority keywords
        high = ["urgent", "emergency", "refund", "money", "charge", "not working"]
        if any(word in query_lower for word in high):
            return "high"
        
        # Medium priority keywords
        medium = ["issue", "problem", "help", "error"]
        if any(word in query_lower for word in medium):
            return "medium"
        
        return "low"
    
    def _is_ticket_status_query(self, query: str) -> bool:
        """
        Detect if the query is asking about ticket status.
        
        Args:
            query: The customer's query
            
        Returns:
            True if the query is about ticket status
        """
        query_lower = query.lower()
        
        # Keywords that indicate ticket status queries
        ticket_keywords = [
            "ticket status", "my ticket", "check ticket", "ticket update",
            "status of my ticket", "track ticket", "tracking", "ticket tracking",
            "where is my ticket", "ticket progress", "show my tickets",
            "view ticket", "view my ticket", "my tickets", "see my ticket",
            "ticket number", "tkt-", "what happened to my ticket"
        ]
        
        return any(keyword in query_lower for keyword in ticket_keywords)
    
    def _extract_ticket_number(self, query: str) -> Optional[str]:
        """
        Extract ticket number from query if present.
        
        Args:
            query: The customer's query
            
        Returns:
            Ticket number if found, else None
        """
        import re
        
        # Match pattern: TKT-YYYYMMDD-XXXX
        pattern = r'TKT-\d{8}-\d{4}'
        match = re.search(pattern, query.upper())
        
        if match:
            return match.group(0)
        
        return None
    
    def _is_exit_query(self, query: str) -> bool:
        """
        Detect if the customer wants to end the conversation.
        
        Only triggers on SHORT, standalone goodbye messages.
        Won't trigger if 'thank you' is part of a longer message.
        
        Args:
            query: The customer's message
            
        Returns:
            True if customer wants to exit
        """
        query_lower = query.lower().strip()
        query_length = len(query_lower)
        
        # Only trigger for SHORT messages (under 50 characters)
        # This prevents "thank you but I also need help with..." from triggering exit
        if query_length > 50:
            return False
        
        # Clear exit signals (these are unambiguous)
        clear_exit_phrases = [
            "bye", "goodbye", "good bye", "bye bye", "byebye",
            "exit", "quit", "done", "end chat", "close chat", "end",
            "that's all", "thats all", "that is all",
            "i'm done", "im done", "i am done",
            "no more questions", "nothing else", "nothing more",
            "that's it", "thats it", "that will be all",
            "have a good day", "have a nice day",
            "see you", "take care", "cya",
            "that's everything", "problem solved", "issue resolved"
        ]
        
        # Check for clear exits
        for phrase in clear_exit_phrases:
            if query_lower == phrase or query_lower == phrase + "!":
                return True
        
        # "Thank you" variants - only if VERY short (just the thank you, nothing else)
        thank_you_exits = [
            "thanks", "thank you", "thankyou", "thx", "ty",
            "thanks!", "thank you!", "ty!", "thx!",
            "thanks!!", "thank you so much", "thanks a lot",
            "ok thanks", "okay thanks", "alright thanks",
            "thanks bye", "thank you bye", "thanks goodbye"
        ]
        
        # Only exact matches for thank you (must be standalone)
        if query_lower in thank_you_exits:
            return True
        
        # Combination phrases (thank you + bye)
        if "bye" in query_lower and ("thank" in query_lower or "thx" in query_lower):
            return True
        
        return False
    
    def _get_farewell_message(self, customer_email: Optional[str] = None) -> str:
        """
        Generate a friendly farewell message.
        
        Args:
            customer_email: Customer's email if known
            
        Returns:
            A personalized farewell message
        """
        session_summary = self.get_session_summary()
        tickets_count = session_summary["tickets_count"]
        
        # Build farewell message
        message = """👋 **Thank you for chatting with us!**

It was my pleasure to assist you today. """

        # Add ticket reminder if any were created
        if tickets_count > 0:
            ticket_numbers = ", ".join(session_summary["tickets_created"])
            message += f"""

📋 **Your Tickets:** {ticket_numbers}

Our support team will follow up with you soon. You can always come back to check your ticket status."""

        # Add email reminder if provided
        if customer_email:
            message += f"""

📧 Updates will be sent to: **{customer_email}**"""

        # Closing
        message += """

---

🌟 **Is there anything else I can help you with?** Just start a new conversation anytime!

Have a wonderful day! 😊"""

        return message
    
    def _execute_function(self, name: str, arguments: Dict) -> str:
        """Execute a function and return the result."""
        # Add customer email to ticket creation if available
        if name == "create_support_ticket" and self.current_customer_email:
            if "customer_email" not in arguments:
                arguments["customer_email"] = self.current_customer_email
        
        result = self._toolkit.execute_function(name, arguments)
        
        # Track created tickets
        if name == "create_support_ticket" and result.success:
            ticket_num = result.data.get("ticket_number")
            if ticket_num:
                self.session_tickets.append(ticket_num)
        
        return str(result)
    
    def handle_query(
        self,
        query: str,
        customer_email: Optional[str] = None,
        context: Optional[Dict] = None
    ) -> AgentResponse:
        """
        Handle a customer query autonomously.
        
        This method:
        1. Analyzes the query
        2. Decides which tools to use
        3. Executes the necessary tools
        4. Generates a helpful response
        5. Creates tickets if needed
        
        Args:
            query: The customer's question or issue
            customer_email: Customer's email for tracking
            context: Additional context (e.g., previous ticket info)
            
        Returns:
            AgentResponse with the result
        """
        self.current_customer_email = customer_email
        tools_used = []
        ticket_created = False
        ticket_number = None
        sources = []
        
        # Build messages for the LLM
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
        
        # Add conversation history
        messages.extend(self.conversation_history[-6:])  # Keep last 3 exchanges
        
        # Add current query
        user_message = f"Customer Query: {query}"
        if customer_email:
            user_message += f"\nCustomer Email: {customer_email}"
        if context:
            user_message += f"\nAdditional Context: {json.dumps(context)}"
        
        messages.append({"role": "user", "content": user_message})
        
        # Detect if customer wants to end the conversation
        if self._is_exit_query(query):
            farewell_message = self._get_farewell_message(customer_email)
            
            # Update conversation history
            self.conversation_history.append({"role": "user", "content": query})
            self.conversation_history.append({"role": "assistant", "content": farewell_message})
            
            return AgentResponse(
                answer=farewell_message,
                state=AgentState.COMPLETE,
                tools_used=[],
                priority="low",
                confidence=1.0,
                metadata={
                    "conversation_ended": True,
                    "session_summary": self.get_session_summary()
                }
            )
        
        # Detect if this is a ticket status query without required info
        is_ticket_query = self._is_ticket_status_query(query)
        ticket_number_in_query = self._extract_ticket_number(query)
        
        # If it's a ticket query but missing info, prompt the user
        if is_ticket_query and not ticket_number_in_query and not customer_email:
            prompt_message = """I'd be happy to help you check your ticket status! 🎫

To look up your ticket, please provide:

📋 **Ticket Number**: Your ticket number (e.g., TKT-20251223-0001)
📧 **Email Address**: The email you used when creating the ticket

If you don't remember your ticket number, just provide your email and I can show you all your tickets!"""
            
            return AgentResponse(
                answer=prompt_message,
                state=AgentState.NEEDS_INPUT,
                tools_used=[],
                priority="medium",
                confidence=1.0,
                metadata={"awaiting": "ticket_number_and_email"}
            )
        
        # If ticket query with email but no ticket number, offer to show all tickets
        if is_ticket_query and not ticket_number_in_query and customer_email:
            # Automatically fetch their tickets
            result = self._toolkit.ticket_tools.get_customer_tickets(customer_email)
            if result.success and result.data:
                tickets_list = result.data
                if len(tickets_list) == 0:
                    answer = f"I couldn't find any tickets associated with {customer_email}. Would you like to create a new support ticket?"
                else:
                    answer = f"📋 **Your Tickets** (found {len(tickets_list)}):\n\n"
                    for t in tickets_list[:5]:  # Show max 5
                        status_emoji = {"open": "🟡", "in_progress": "🔵", "resolved": "✅", "closed": "⚫"}.get(t.get("status", ""), "⚪")
                        answer += f"{status_emoji} **{t.get('ticket_number')}** - {t.get('title', 'No title')}\n"
                        answer += f"   Status: {t.get('status')} | Priority: {t.get('priority')}\n\n"
                    
                    if len(tickets_list) > 5:
                        answer += f"... and {len(tickets_list) - 5} more tickets.\n"
                    
                    answer += "\nWould you like details on a specific ticket? Just provide the ticket number!"
                
                return AgentResponse(
                    answer=answer,
                    state=AgentState.COMPLETE,
                    tools_used=["view_my_tickets"],
                    priority="medium",
                    confidence=1.0
                )
        
        # Check if we should force ticket creation
        force_ticket = self._should_create_ticket(query) and self.config.auto_create_tickets
        priority = self._classify_priority(query)
        
        # Agent loop - let LLM decide what to do
        for iteration in range(self.config.max_tool_calls):
            # Get LLM response with function calling
            response = self.llm.generate(messages, self.functions)
            
            # Check for function calls
            if response["function_calls"]:
                for func_call in response["function_calls"]:
                    func_name = func_call["name"]
                    func_args = func_call["arguments"]
                    
                    logger.info(f"Agent calling function: {func_name}")
                    tools_used.append(func_name)
                    
                    # Execute the function
                    result = self._execute_function(func_name, func_args)
                    
                    # Track ticket creation
                    if func_name == "create_support_ticket":
                        ticket_created = True
                        # Extract ticket number from result
                        if "TKT-" in result:
                            import re
                            match = re.search(r'TKT-[\d-]+', result)
                            if match:
                                ticket_number = match.group()
                    
                    # Track sources from FAQ answers
                    if func_name == "answer_faq" and "sources" in result:
                        try:
                            result_data = json.loads(result.replace("'", '"'))
                            sources = result_data.get("sources", [])
                        except:
                            pass
                    
                    # Add function result to messages
                    messages.append({
                        "role": "assistant",
                        "content": f"Function {func_name} called."
                    })
                    messages.append({
                        "role": "user",
                        "content": f"Function {func_name} result: {result}"
                    })
            
            else:
                # No function calls, LLM has finished
                break
        
        # If we should force ticket but none was created, do it now
        if force_ticket and not ticket_created:
            logger.info("Force creating ticket for urgent query")
            tools_used.append("create_support_ticket")
            
            result = self._toolkit.ticket_tools.create_ticket(
                title=f"[AUTO] {query[:50]}...",
                description=f"Customer Query:\n{query}\n\nAuto-created due to urgent keywords detected.",
                priority=priority,
                customer_email=customer_email,
                category="auto_escalation"
            )
            
            if result.success:
                ticket_created = True
                ticket_number = result.data.get("ticket_number")
        
        # Get final response from LLM
        if not response.get("content"):
            # Generate a summary response
            messages.append({
                "role": "user",
                "content": "Please provide a final, helpful response to the customer summarizing what you did."
            })
            response = self.llm.generate(messages)
        
        final_answer = response["content"] or "I'm here to help! I've processed your request."
        
        # Add ticket acknowledgement with friendly, empathetic messaging
        if ticket_created and ticket_number and ticket_number not in final_answer:
            # Priority-based acknowledgement messages
            acknowledgements = {
                "critical": f"""

🚨 **Urgent Issue Escalated**

I understand this is a critical matter that needs immediate attention. I've escalated your case to our senior support team.

📋 **Your Ticket:** {ticket_number}
⚡ **Priority:** CRITICAL - Highest Priority
👥 **Status:** Assigned to Senior Support Team

A dedicated support specialist will contact you **within the next 1-2 hours**. Please keep an eye on your email for updates.

If this is a security emergency, please also contact our emergency line directly.

We take this very seriously and will resolve this as quickly as possible. 🙏""",

                "high": f"""

⚠️ **Issue Escalated to Support Team**

I've recognized that your concern requires personal attention from our support team. Your issue has been escalated and prioritized.

📋 **Your Ticket:** {ticket_number}
⚡ **Priority:** HIGH
👥 **Status:** Escalated to Human Support

A support representative will reach out to you **within 4-6 hours**.

We understand how important this is to you, and we're committed to resolving it quickly. Thank you for your patience! 💪""",

                "medium": f"""

📋 **Support Ticket Created**

To ensure your concern gets the proper attention it deserves, I've created a support ticket for you.

📋 **Your Ticket:** {ticket_number}
⚡ **Priority:** MEDIUM  
👥 **Status:** Queued for Review

Our team will review your case and get back to you **within 24 hours**.

You can use this ticket number to check your status anytime. We're here to help! 😊""",

                "low": f"""

📝 **Ticket Created for Follow-Up**

I've noted your feedback and created a ticket for our team to review.

📋 **Your Ticket:** {ticket_number}

Our team will review this and follow up if needed. Thank you for reaching out! 🙂"""
            }
            
            # Get the appropriate message based on priority
            ticket_message = acknowledgements.get(priority, acknowledgements["medium"])
            
            # Add exit instruction so user knows how to leave
            ticket_message += """

---
💬 **Need anything else?** Just ask!
🚪 **All done?** Type "bye" or "done" to end this chat."""
            
            final_answer += ticket_message
        
        # Update conversation history
        self.conversation_history.append({"role": "user", "content": query})
        self.conversation_history.append({"role": "assistant", "content": final_answer})
        
        # Calculate confidence (rough estimate)
        confidence = 0.8 if sources else 0.5
        if ticket_created:
            confidence = 0.6  # Lower confidence when we needed to escalate
        
        return AgentResponse(
            answer=final_answer,
            state=AgentState.COMPLETE,
            tools_used=tools_used,
            ticket_created=ticket_created,
            ticket_number=ticket_number,
            priority=priority,
            confidence=confidence,
            sources=sources,
            metadata={
                "customer_email": customer_email,
                "iterations": iteration + 1,
                "session_tickets": self.session_tickets.copy()
            }
        )
    
    def reset_session(self):
        """Reset the conversation session."""
        self.conversation_history = []
        self.current_customer_email = None
        self.session_tickets = []
    
    def get_session_summary(self) -> Dict:
        """Get a summary of the current session."""
        return {
            "messages_count": len(self.conversation_history),
            "customer_email": self.current_customer_email,
            "tickets_created": self.session_tickets,
            "tickets_count": len(self.session_tickets)
        }


# ============================================
# Quick Start Functions
# ============================================

def create_agent(
    llm_provider: str = "ollama",
    llm_model: str = "llama3.2",
    auto_create_tickets: bool = True
) -> CustomerAgent:
    """
    Create a customer support agent with sensible defaults.
    
    Args:
        llm_provider: The LLM provider (ollama, groq)
        llm_model: Model name to use
        auto_create_tickets: Whether to auto-create tickets for urgent issues
        
    Returns:
        Configured CustomerAgent instance
    """
    config = AgentConfig(
        llm_provider=llm_provider,
        llm_model=llm_model,
        auto_create_tickets=auto_create_tickets
    )
    return CustomerAgent(config=config)


def quick_handle(
    query: str,
    customer_email: Optional[str] = None
) -> AgentResponse:
    """
    Quickly handle a customer query with default settings.
    
    Usage:
        from rag.customer_agent import quick_handle
        
        response = quick_handle("My payment failed!")
        print(response)
    """
    agent = create_agent()
    return agent.handle_query(query, customer_email)


# ============================================
# CLI Interface
# ============================================

def main():
    """Run the agent in interactive mode."""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    print("=" * 60)
    print("🤖 Customer Support AI Agent")
    print("=" * 60)
    print("\nThis agent can answer questions and create tickets automatically.")
    print("Commands: 'quit' to exit, 'reset' to clear history, 'status' for session info")
    print("-" * 60)
    
    # Get customer email (optional)
    email = input("\n📧 Your email (optional, press Enter to skip): ").strip()
    if not email:
        email = None
    else:
        print(f"✓ Session linked to: {email}")
    
    # Create agent
    try:
        agent = create_agent()
        print("✓ Agent initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize agent: {e}")
        print("\nMake sure Ollama is running: ollama serve")
        return
    
    print("\n" + "=" * 60)
    print("Ready! Ask me anything.")
    print("=" * 60)
    
    while True:
        try:
            query = input("\n❓ You: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye! Have a great day!")
                break
            
            if query.lower() == 'reset':
                agent.reset_session()
                print("🔄 Session reset!")
                continue
            
            if query.lower() == 'status':
                status = agent.get_session_summary()
                print(f"\n📊 Session Status:")
                print(f"   Messages: {status['messages_count']}")
                print(f"   Tickets: {status['tickets_count']}")
                if status['tickets_created']:
                    print(f"   Ticket Numbers: {', '.join(status['tickets_created'])}")
                continue
            
            print("\n⏳ Processing...")
            
            # Handle the query
            response = agent.handle_query(query, customer_email=email)
            
            print(f"\n🤖 Agent: {response.answer}")
            
            if response.tools_used:
                print(f"\n   🔧 Tools used: {', '.join(response.tools_used)}")
            
            if response.ticket_created:
                print(f"   📋 Ticket: {response.ticket_number}")
                print(f"   ⚡ Priority: {response.priority}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            logger.exception("Error handling query")


if __name__ == "__main__":
    main()
