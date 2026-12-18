from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.prompts import base
from pydantic import Field
import sys

print("python-facts: start", file=sys.stderr)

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


@mcp.resource(
    "facts://topics",
    mime_type="application/json",
    name="topics",
    description="Available topics"
)
def list_facts() -> list[str]:
    return list(FACTS.keys())


@mcp.resource(
    "facts://topics/{topic}",
    mime_type="text/plain",
    name="fact",
    description="A topic fact."
)
def fetch_fact(
    topic: str = Field(description="Python related topic")
) -> str:
    if topic not in FACTS:
        raise ValueError(f"Topic id {topic} not found. Choose one from available: {', '.join(list(FACTS.keys()))}")

    return FACTS[topic]


@mcp.prompt(
    name="quiz",
    description="Returns python related quiz"
)
def prepare_quiz(
    topic: str = Field(description="Topic to prepare quiz about"),
) -> list[base.Message]:
    prompt = f"""
        Your goal is to prepare a quiz using provided topic as base.

        The topic of the quiz is:
        <topic>
        {topic}
        </topic>

        Prepare 3 questions from provided topic, one after one. Wait for the user response after asking question.
        Use python_fact tool first.
        """

    return [
        base.UserMessage(prompt)
    ]


if __name__ == "__main__":
    mcp.run()