"""Lab 17: my own MCP server (python-facts) plugged into a deep agent.

In lab 3 the agent used OTHER people's MCP servers (DeepWiki, LangChain docs).
Today it uses YOURS: src/agent_lab/lab16/lab16_mcp_server.py (tool + 2 resources + quiz prompt).
This script plays BOTH roles from yesterday's "server side vs app side" split:
  - the APP:   discovers resources and prompts, shows topics (like "@"), fetches the prompt (like "/quiz")
  - the AGENT: a deep agent that only gets the TOOLS (the model picks those)

Flow:
  1. client starts your server as a subprocess over stdio (you do NOT run `mcp dev` today)
  2. agent tools  = get_tools() + allow list                         (TODO 2)
  3. app discovery = list_resources / list_resource_templates / list_prompts  (TODO 3, READY to print)
  4. app reads facts://topics, respecting mimeType                   (TODO 4)
  5. user picks a topic (--topic), app fetches the quiz prompt       (TODO 5)
  6. the prompt's messages go to the agent, the agent calls python_fact and writes the quiz

Your job: TODO 1-5, then TODO 6 (no code, see the bottom).
Run:  uv run python src/agent_lab/lab17/lab17_mcp_agent.py --topic generators
Cost: Haiku 5.5, well under 1 cent per run.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()
MODEL = "anthropic:claude-haiku-5-5"
SERVER_NAME = "python-facts"
SERVER_FILE = Path(__file__).resolve().parents[1] / "lab16" / "lab16_mcp_server.py"
ALLOWED_TOOLS = {"python_fact"}

SYSTEM_PROMPT = (
    "You are a Python tutor. Before you ask any quiz question about a topic, "
    "call python_fact for that topic and base the questions on its result. "
    "Never invent facts that are not in the tool result."
)


# ---------------------------------------------------------------- TODO 1: connection
# Describe how to START your server. Transport "stdio": the client launches the process
# itself and talks to it over stdin/stdout, so it needs a command and args.
# Use sys.executable as the command (= the .venv Python that `uv run` gave you)
# and SERVER_FILE as the only arg. Your server must end with `mcp.run()` under
# `if __name__ == "__main__":` (stdio is the default transport).
CONNECTIONS = {
    SERVER_NAME: {
       "transport": "stdio",
       "command": sys.executable,
       "args": [str(SERVER_FILE)]
    }
}


# ---------------------------------------------------------------- TODO 2: tools for the agent
async def load_agent_tools(client: MultiServerMCPClient) -> list:
    """Return only the tools from ALLOWED_TOOLS. Fail fast if one is missing (lab 3)."""

    fetched = await client.get_tools(server_name=SERVER_NAME)
    tools = [tool for tool in fetched if tool.name in ALLOWED_TOOLS]

    missing = ALLOWED_TOOLS - {tool.name for tool in tools}
    if missing:
        available = ", ".join(tool.name for tool in fetched)
        raise RuntimeError(f"Missing tools {sorted(missing)} on {SERVER_NAME}. Available: {available}")

    return tools


# ---------------------------------------------------------------- TODO 3-5: the app side
async def app_side(client: MultiServerMCPClient, topic: str) -> list:
    """Everything the APPLICATION does. Returns the prompt messages for the agent."""
    async with client.session(SERVER_NAME) as session:
        resources = (await session.list_resources()).resources
        templates = (await session.list_resource_templates()).resourceTemplates
        prompts = (await session.list_prompts()).prompts

        print("[app] resources:", [(str(r.uri), r.mimeType) for r in resources])
        print("[app] templates:", [t.uriTemplate for t in templates])
        print("[app] prompts:  ", [(p.name, [a.name for a in p.arguments or []]) for p in prompts])

        topics_res = next(r for r in resources if r.name == "topics")
        content = (await session.read_resource(topics_res.uri)).contents[0]
        topics = json.loads(content.text) if content.mimeType == "application/json" else content.text

        print("[app] topics for @:", topics)
        if topic not in topics:
            raise SystemExit(f"Unknown topic {topic!r}, pick one of {topics}")

        quiz = next(p for p in prompts if p.name == "quiz")
        arg_name = quiz.arguments[0].name
        messages = await client.get_prompt(SERVER_NAME, quiz.name, arguments={arg_name: topic})

        print("[app] prompt messages:", [m.content for m in messages])
        return messages


# ---------------------------------------------------------------- READY: agent + checks
async def main(topic: str) -> None:
    client = MultiServerMCPClient(CONNECTIONS)

    tools = await load_agent_tools(client)
    print("[agent] tools:", [t.name for t in tools])

    messages = await app_side(client, topic)

    agent = create_deep_agent(model=MODEL, tools=tools, system_prompt=SYSTEM_PROMPT)
    result = await agent.ainvoke({"messages": messages})

    fact_calls = [
        tc for m in result["messages"] if isinstance(m, AIMessage)
        for tc in m.tool_calls if tc["name"] == "python_fact"
    ]
    fact_results = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.name == "python_fact"]
    answer = result["messages"][-1].content
    answer = answer if isinstance(answer, str) else " ".join(b.get("text", "") for b in answer if isinstance(b, dict))

    print("\n=== quiz ===\n" + answer)

    checks = {
        "C1 only allowed tools given to the agent": {t.name for t in tools} == ALLOWED_TOOLS,
        "C2 prompt from the server reached the agent": bool(messages) and topic in str(messages[0].content),
        "C3 agent called python_fact": bool(fact_calls),
        "C4 ... with the chosen topic": any(tc["args"].get("topic") == topic for tc in fact_calls),
        "C5 tool result was not an error": bool(fact_results) and all(m.status != "error" for m in fact_results),
        "C6 the answer contains a question": "?" in answer,
    }
    print()
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    print(f"{sum(checks.values())}/{len(checks)}")


# ---------------------------------------------------------------- TODO 6 (no code)
# Add this line at the top of lab16_mcp_server.py (after the imports):
#     print("python-facts: start", file=sys.stderr)      # stderr! stdout is the MCP channel
# Run the lab again and count how many times "python-facts: start" appears.
#   a) Which steps started a NEW server process? (get_tools, app_side, get_prompt, the tool call...)
#   b) What would happen if you used print(...) to STDOUT in the server instead?
#   c) Look at `async with client.session(...)` in app_side: why did that block cost only ONE start
#      even though it made 4 requests? How would you give the agent tools that reuse one process?
#      (hint: langchain_mcp_adapters.tools.load_mcp_tools(session))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="generators")
    asyncio.run(main(parser.parse_args().topic))
