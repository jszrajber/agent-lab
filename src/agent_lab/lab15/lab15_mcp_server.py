from mcp.server.fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP("python-facts")

FACTS = {
    "mutability": "Lists, dicts and sets are mutable; int, str and tuples are not. "
                  "A mutable default argument (def f(x=[])) is shared between calls.",
    "generators": "Calling a function with yield only creates a generator object; the body runs on the first next(). "
                  "A generator is single-use: once exhausted, it yields nothing.",
    "decorators": "@deco above a function means f = deco(f). The decorator body runs once, at definition; "
                  "the wrapper runs on every call. Use functools.wraps.",
    "mcp": "MCP is a standard for connecting agents to tools that live in a separate process. "
           "The client asks the server for tools with ListToolsRequest and calls them with CallToolRequest.",
}


@mcp.tool()
def python_fact(topic: str = Field(description="Python topic, e.g. 'generators'")) -> str:
    """Return a short cheat-sheet fact about a Python or MCP concept. Use it before quizzing the user on that topic, e.g. generators."""

    if topic not in FACTS:
        raise ValueError(f"We do not have any informations about {topic}. You can ask about {', '.join(FACTS.keys())}")

    return FACTS[topic]


if __name__ == "__main__":
    mcp.run()