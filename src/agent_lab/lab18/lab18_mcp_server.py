"""Lab 18, part 1: the SERVER. A slow MCP tool that reports progress and sends logs.

GOAL AND WHY
    Until now every tool answered at once. Real tools are slow (research, indexing, a big
    download), and while they run the user sees nothing. MCP lets the server talk to the
    client DURING a tool call with notifications that are not the result:
      - log notifications       -> "building a cheat sheet for 4 topics" / "unknown topic"
      - progress notifications  -> 1/4, 2/4, 3/4, 4/4
    On the server you send both through a `Context` object that FastMCP injects into the tool.

WHAT YOU WRITE HERE: TODO 1-4 (4 short changes, all inside build_cheatsheet).
Run nothing here directly; the client in lab18_progress.py starts this server over stdio.

DATA SHAPES
    topics -> list[str], e.g. ["generators", "asyncio", "decorators", "mutability"]
    return -> str, one line per KNOWN topic: "- generators: <fact>"
"""
import asyncio
import sys

from mcp.server.fastmcp import Context, FastMCP
from pydantic import Field

print("python-facts (lab 18): start", file=sys.stderr)  # stderr! stdout is the JSON-RPC channel

mcp = FastMCP("python-facts")

FACTS = {
    "mutability": "Lists, dicts and sets are mutable; int, str and tuples are not.",
    "generators": "Calling a function with yield only creates a generator; the body runs on the first next().",
    "decorators": "@deco above a function means f = deco(f); the wrapper runs on every call.",
    "mcp": "MCP connects agents to tools that live in a separate process.",
}
STEP_SECONDS = 0.5  # pretend every topic takes a while to "research"


@mcp.tool()
async def build_cheatsheet(
    ctx: Context,
    topics: list[str] = Field(description="Python topics, e.g. ['generators', 'decorators']"),
) -> str:
    """Build a cheat sheet with one short fact per Python topic. Slow: about half a second per topic."""
    total = len(topics)
    lines = []

    await ctx.info(f"Topics to process: {total}")

    for i, topic in enumerate(topics, start=1):
        await asyncio.sleep(STEP_SECONDS)  # async sleep: the event loop can send notifications meanwhile
        if topic in FACTS:
            lines.append(f"- {topic}: {FACTS[topic]}")
        else:
            await ctx.warning(f"Unnknow topic: {i}: {topic}")

        await ctx.report_progress(i, total, f"{topic} done")

    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
