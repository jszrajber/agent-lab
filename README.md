## Setup

```bash
uv sync
echo "ANTHROPIC_API_KEY=your_key" > .env
uv run python src/agent_lab/lab4_memory.py kuba     # chat on thread "kuba" (/history, /fork N text, /quit)
uv run python src/agent_lab/lab4_memory.py --demo   # checkpointer without thread_id -> ValueError
```

## Labs

| # | Topic | What I learned |
|---|-------|----------------|
| 1 | First deep agent (`src/agent_lab/lab1_tutor.py`) | Model + system prompt + tools; the model sees a tool's name, docstring and argument schema, so the docstring decides whether the tool gets used |
| 2 | Agent with two tools (`src/agent_lab/lab2_tools.py`) | Tools return errors as text so the model can self-correct; the model can call several tools in one `AIMessage`, each result comes back as a `ToolMessage` matched by `tool_call_id` |
| 3 | Agent with two MCP servers (`src/agent_lab/lab3_mcp_multi.py`) | MCP tools live in a separate server process, but to the model they are ordinary tools; one `MultiServerMCPClient` combines DeepWiki + LangChain docs; an allow list limits the agent to the tools it needs and fails fast if a server renames one; a tool is only used when the prompt supplies its required args (e.g. `repoName`) |
| 4 | Chat with persistent memory and time travel (`src/agent_lab/lab4_memory.py`) | A checkpointer saves state per `thread_id`: without `thread_id` it raises `ValueError`, without a checkpointer `thread_id` is silently ignored; `MemorySaver` dies with the process, `SqliteSaver` survives restarts; `/fork` resumes from an old `checkpoint_id` and creates a branch (one thread is a tree, `parent_config` points to the parent); memory is a harness feature, the model doesn't know about it |