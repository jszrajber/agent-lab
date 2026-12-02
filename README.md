## Setup

```bash
uv sync
echo "ANTHROPIC_API_KEY=your_key" > .env
uv run python labs/lab2_tools.py
```

## Labs

| # | Topic | What I learned |
|---|-------|----------------|
| 1 | First deep agent (`src/agent_lab/lab1_tutor.py`) | Model + system prompt + tools; the model sees a tool's name, docstring and argument schema, so the docstring decides whether the tool gets used |
| 2 | Agent with two tools (`labs/lab2_tools.py`) | Tools return errors as text so the model can self-correct; the model can call several tools in one `AIMessage`, each result comes back as a `ToolMessage` matched by `tool_call_id` |