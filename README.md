## Setup

```bash
uv sync
echo "ANTHROPIC_API_KEY=your_key" > .env
uv run python src/agent_lab/lab4_memory.py kuba     # chat on thread "kuba" (/history, /fork N text, /quit)
uv run python src/agent_lab/lab4_memory.py --demo   # checkpointer without thread_id -> ValueError
uv run python src/agent_lab/lab5_hitl.py            # note-taking agent that asks before writing/editing/deleting files (/exit)
uv run python src/agent_lab/lab6_files.py           # study assistant with read-only reference, persistent notes and scratch in state
```

## Labs

| # | Topic | What I learned |
|---|-------|----------------|
| 1 | First deep agent (`src/agent_lab/lab1_tutor.py`) | Model + system prompt + tools; the model sees a tool's name, docstring and argument schema, so the docstring decides whether the tool gets used |
| 2 | Agent with two tools (`src/agent_lab/lab2_tools.py`) | Tools return errors as text so the model can self-correct; the model can call several tools in one `AIMessage`, each result comes back as a `ToolMessage` matched by `tool_call_id` |
| 3 | Agent with two MCP servers (`src/agent_lab/lab3_mcp_multi.py`) | MCP tools live in a separate server process, but to the model they are ordinary tools; one `MultiServerMCPClient` combines DeepWiki + LangChain docs; an allow list limits the agent to the tools it needs and fails fast if a server renames one; a tool is only used when the prompt supplies its required args (e.g. `repoName`) |
| 4 | Chat with persistent memory and time travel (`src/agent_lab/lab4_memory.py`) | A checkpointer saves state per `thread_id`: without `thread_id` it raises `ValueError`, without a checkpointer `thread_id` is silently ignored; `MemorySaver` dies with the process, `SqliteSaver` survives restarts; `/fork` resumes from an old `checkpoint_id` and creates a branch (one thread is a tree, `parent_config` points to the parent); memory is a harness feature, the model doesn't know about it |
| 5 | Human-in-the-loop note-taking agent (`src/agent_lab/lab5_hitl.py`) | `interrupt_on` pauses before a tool runs and the state waits in the checkpointer until `Command(resume={"decisions": [...]})`; each tool gets its own `allowed_decisions` (`write_file`: approve/edit/reject, `edit_file` and `delete`: approve/reject); `edit` must send the full `args`; after `reject` the model may propose again, so the loop is `while`, not `if`; the model distrusts the framework's "edited by reviewer" note inside a tool result (prompt-injection defense) until the system prompt says edits are expected; decisions are validated against `review_configs`, so a typo is re-asked instead of silently rejecting; `FilesystemBackend(virtual_mode=True)` writes real files but keeps the agent inside `root_dir` |
| 6 | Agent with three kinds of file storage (`src/agent_lab/lab6_files.py`) | The backend decides where files live while the model always sees the same file tools; `CompositeBackend` routes by path prefix: `/reference/` and `/notes/` go to `FilesystemBackend(virtual_mode=True)` on disk, everything else to `StateBackend` (scratch tied to the thread, gone in a new `thread_id`); notes survive even a process restart, unlike `MemorySaver`; `FilesystemPermission` with write deny on `/reference/**` makes the cheat sheet read-only (first matching rule wins, no match = allowed); without a system prompt the agent overwrote notes and blamed "file permissions", and describing the folders in the prompt made it read before appending and skip the doomed write (4.1 s → 1.5 s): backend and permissions are hard limits, the prompt makes the agent behave well inside them |