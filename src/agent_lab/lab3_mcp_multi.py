import asyncio

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()


async def prepare_tools():
    client = MultiServerMCPClient({     # Newer alternative: langchain.mcp.MCPAdapter (langchain>=1.4, beta)
        "docs-langchain": {
            "transport": "streamable_http",
            "url": "https://docs.langchain.com/mcp",
        },
        "deepwiki":  {
            "transport": "streamable_http",
            "url": "https://mcp.deepwiki.com/mcp"
        }
    })
    tools = await client.get_tools()
    ALLOWED = {"ask_wiki_question", "search_docs_by_lang_chain"}

    names = {t.name for t in tools}
    print("Available:", names)
    missing = ALLOWED - names
    if missing:
        raise SystemExit(f"Not on servers: {missing}")

    return [t for t in tools if t.name in ALLOWED]


QUESTION = (
    "1) Using the LangChain docs, explain how MultiServerMCPClient connects to MCP servers "
    "and what transports it supports. "
    "2) Then, using DeepWiki on the repo langchain-ai/langchain-mcp-adapters, "
    "tell me which file defines MultiServerMCPClient."
)


async def main():
    tools = await prepare_tools()
    agent = create_deep_agent(
        model="anthropic:claude-haiku-5-5",
        tools=tools
    )

    response = await agent.ainvoke({"messages": [{"role": "user", "content": QUESTION}]})

    for m in response['messages']:
        m.pretty_print()


if __name__ == "__main__":
    asyncio.run(main())
