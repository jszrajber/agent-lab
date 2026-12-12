"""Lab 12, part 1: the agent that runs as a SERVICE (langgraph dev), not as a script.

Until now every lab did `agent.invoke(...)` inside the script and the process ended.
Here this file only DEFINES the agent. `langgraph dev` imports it, keeps it running
and exposes it over HTTP. The client (lab12_client.py) talks to it with langgraph-sdk.

The agent: a helpdesk for a small shop.
  - lookup_order(order_id)        read-only, but each user sees ONLY their own orders
  - issue_refund(order_id, amount) money leaves the company -> needs human approval (HITL)
Who is asking comes from `context={"user_id": ...}` that the client sends with each run.

Setup (once):
  uv add "langgraph-cli[inmem]"
  TODO 1: create langgraph.json in the REPO ROOT (next to pyproject.toml), see below
  uv run langgraph dev            # API on http://127.0.0.1:2024, Studio link in the output
  uv run python src/agent_lab/lab12/lab12_client.py    # in a second terminal

Your job: TODO 1-2 here, TODO 3 in lab12_client.py.
Cost: Haiku 5.5, ~1-2 cents per client run
"""

from dataclasses import dataclass

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.runtime import get_runtime

load_dotenv()
MODEL = "anthropic:claude-haiku-5-5"

# TODO 1: langgraph.json (repo root). The server reads it to know WHAT to run.
#   - "dependencies": what to install/import, here the current project: ["."]
#   - "graphs": {"<graph id>": "<path to file>:<variable name>"}
#               graph id = "helpdesk" (the client uses this name), variable = agent
#   - "env": path to the file with ANTHROPIC_API_KEY
#   Look at the "Local Deployment" lesson for the exact shape.

# Fake shop data: which user owns which order. The server keeps this in its own process.
ORDERS = {
    "A-1042": {"user_id": "kuba", "item": "mechanical keyboard", "price": 89.0, "status": "delivered, damaged"},
    "A-1043": {"user_id": "kuba", "item": "USB-C cable", "price": 9.0, "status": "delivered"},
    "B-2001": {"user_id": "ola", "item": "standing desk", "price": 349.0, "status": "in transit"},
}

SYSTEM_PROMPT = """You are the helpdesk agent of a small online shop.
- Use lookup_order to check an order before you talk about it.
- If an order is damaged and the customer asks for a refund, call issue_refund
  with the full price. A human approves every refund, so just call the tool.
- Answer in at most 3 sentences."""


@dataclass
class Ctx:
    """Per-run data from the client (`context=` in runs.wait). NOT stored in the thread."""
    user_id: str = "anonymous"


@tool
def lookup_order(order_id: str) -> str:
    """Look up one of the CURRENT customer's orders by id, e.g. 'A-1042'."""
    user_id = get_runtime(Ctx).context.user_id
    order = ORDERS.get(order_id)
    if order is None or order["user_id"] != user_id:  # someone else's order looks like a missing one
        return f"Order {order_id} not found for this customer."
    return f"Order {order_id}: {order['item']}, {order['price']} USD, status: {order['status']}."


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order. Requires human approval before it runs."""
    return f"Refund of {amount} USD for order {order_id} issued."


# TODO 2: build the agent and assign it to the variable `agent`
#   (the name must match what you wrote in langgraph.json).
#   - model=MODEL, system_prompt=SYSTEM_PROMPT, tools=[lookup_order, issue_refund]
#   - context_schema=Ctx, so runtime.context has user_id
#   - interrupt_on: issue_refund needs a human, allowed decisions approve and reject
#   Question to think about: in lab 4 and 5 you passed checkpointer=... Do you need it here?
#   Experiment AFTER the lab works: add checkpointer=MemorySaver() and restart `langgraph dev`.
agent = create_deep_agent(
  model=MODEL,
  system_prompt=SYSTEM_PROMPT,
  tools=[lookup_order, issue_refund],
  context_schema=Ctx,
  interrupt_on={'issue_refund': {"allowed_decisions": ["approve", "reject"]}}
)
