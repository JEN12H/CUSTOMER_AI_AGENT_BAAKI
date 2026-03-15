from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
import uvicorn
from logicore.agents import Agent
from demo import _load_system_prompt

# Import tools and prompts from demo.py
from demo import (
    answer_faq,
    search_knowledge_base,
    add_to_knowledge_base,
    create_ticket,
    get_ticket,
    get_customer_tickets,
    update_ticket_status,
    add_ticket_comment,
    list_open_tickets,
    log_query,
    get_customer_history
)

app = FastAPI(
    title="Customer Support Agent API",
    description="API for the Baaki Agent Customer Support System",
    version="1.0.0"
)

# Initialize the Agent
agent = Agent(
    llm="ollama", 
    model="gpt-oss:20b-cloud",
    system_message=_load_system_prompt(),
    debug=True,
    # stream=False  # Disabled streaming for simple JSON REST responses
)

# Register all the customer support tools
agent.register_tool_from_function(answer_faq)
agent.register_tool_from_function(search_knowledge_base)
agent.register_tool_from_function(add_to_knowledge_base)
agent.register_tool_from_function(create_ticket)
agent.register_tool_from_function(get_ticket)
agent.register_tool_from_function(get_customer_tickets)
agent.register_tool_from_function(update_ticket_status)
agent.register_tool_from_function(add_ticket_comment)
agent.register_tool_from_function(list_open_tickets)
agent.register_tool_from_function(log_query)
agent.register_tool_from_function(get_customer_history)

class ChatRequest(BaseModel):
    query: str
    customer_email: Optional[str] = None
    customer_name: Optional[str] = None
    ticket_number: Optional[str] = None
    additional_context: Optional[Dict[str, Any]] = None
    
class ChatResponse(BaseModel):
    response: str

@app.get("/")
def read_root():
    return {"message": "Customer Support Agent API is running. Send POST requests to /chat."}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Send a natural language query to the AI Support Agent.
    Includes optional context injection for frontend integration.
    """
    try:
        # Build context prefix from optional fields provided by the frontend
        context_parts = []
        if request.customer_name:
            context_parts.append(f"Customer Name: {request.customer_name}")
        if request.customer_email:
            context_parts.append(f"Customer Email: {request.customer_email}")
        if request.ticket_number:
            context_parts.append(f"Ticket Number: {request.ticket_number}")
        if request.additional_context:
            context_parts.append(f"Additional Context Data: {request.additional_context}")
            
        # Inject system context silently directly before the user's question
        final_query = request.query
        if context_parts:
            context_header = (
                "[SYSTEM CONTEXT PROVIDED BY FRONTEND]\n"
                + "\n".join(context_parts) + "\n"
                + "CRITICAL INSTRUCTION: You already have the user's email. "
                + "DO NOT ask the user for their ticket number. "
                + "Instead, immediately use the 'get_customer_tickets' tool to look up their tickets for them!\n"
                + "[/SYSTEM CONTEXT]\n\nCustomer Message:\n"
            )
            final_query = context_header + request.query

        # Pass the formatted query to the agentry framework
        response = await agent.chat(final_query)
        return ChatResponse(response=str(response))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
