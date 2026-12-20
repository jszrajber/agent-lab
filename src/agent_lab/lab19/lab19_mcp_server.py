"""Lab 19, part 1: the SERVER. A tool that needs an LLM, but the server has no API key.

GOAL AND WHY
    Some tools need a model inside: "explain this simply", "summarize this file", "write a
    quiz question". The obvious way is to put an API key on the server and call Claude from
    there. Then the SERVER pays for every call, holds a secret, and picks the model.
    Sampling turns this around: the server sends a `sampling/createMessage` REQUEST to the
    client ("please run this prompt on your model") and waits for the answer. The client
    owns the key, picks the model, pays, and can refuse.
    This is the first time in the course the SERVER sends a request to the CLIENT
    (until now: the client asked, the server answered; notifications were one-way).

WHAT YOU WRITE HERE: TODO 1-3 (all inside explain_simply).
Run nothing here directly; the client in lab19_sampling.py starts this server over stdio.

DATA SHAPES
    ctx.session                       -> ServerSession, the server's side of the MCP connection
    ctx.session.create_message(...)   -> CreateMessageResult
        result.content                -> TextContent (type="text", text="...")  (one block, not a list)
        result.model                  -> str, the model the CLIENT chose, e.g. "claude-haiku-5-5"
        result.stopReason             -> "endTurn" / "maxTokens" / ... (may be None)
"""
import os
import sys

from mcp import types
from mcp.server.fastmcp import Context, FastMCP
from pydantic import Field

print("python-facts (lab 19): start", file=sys.stderr)  # stderr! stdout is the JSON-RPC channel

mcp = FastMCP("python-facts")

SYSTEM_PROMPT = (
    "You explain Python concepts to a beginner. Answer in at most 3 sentences, "
    "with one tiny code example inline. No headings, no bullet lists."
)
MAX_TOKENS = 300


@mcp.tool()
async def explain_simply(
    topic: str = Field(description="A Python concept, e.g. 'generators' or 'decorators'"),
    ctx: Context = None,  # given: FastMCP injects it by the type hint and hides it from the schema (lab 18)
) -> str:
    """Explain one Python concept in 3 beginner-friendly sentences."""
    await ctx.info(f"server has API key: {bool(os.environ.get('ANTHROPIC_API_KEY'))}")

    caps = types.ClientCapabilities(sampling=types.SamplingCapability())
    cap = ctx.session.check_client_capability(caps)

    if not cap:
        raise ValueError("explain_simply needs sampling. Connect with a client that has a sampling_callback.")

    result = await ctx.session.create_message(
        messages=[
            types.SamplingMessage(
                role="user",
                content=types.TextContent(type="text", text=f"Explain: {topic}")
            )
            ],
        max_tokens=MAX_TOKENS,
        system_prompt=SYSTEM_PROMPT
        )

    await ctx.info(f'sampled by {result.model}')

    if result.content.type == "text":
        return result.content.text
    else:
        raise ValueError(f"expected text from the client, got {result.content.type}")

if __name__ == "__main__":
    mcp.run()
