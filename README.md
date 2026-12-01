# agent-lab

My learning log on the way to better understand AI Engineering.
Hands-on labs with LangChain Deep Agents and Claude, plus Python fundamentals.

## Setup

```bash
uv sync
echo "ANTHROPIC_API_KEY=your_key" > .env
uv run python src/agent_lab/lab1_tutor.py
```

## Labs

| # | Topic | What I learned |
|---|-------|----------------|
| 1 | First deep agent (`lab1_tutor.py`) | Model + system prompt + tools; the model only sees a tool's name and docstring, so the docstring decides whether the tool gets used |