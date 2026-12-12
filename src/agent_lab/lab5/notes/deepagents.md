# Deepagents

Notes on the deepagents project.

## Overview

Deepagents is a LangChain library for building agents that handle complex, multi-step tasks. It is built on LangGraph and bundles several patterns that basic tool-calling agents often lack:

- **Planning:** a built-in todo/planning tool lets the agent break a task into steps and track progress.
- **Filesystem access:** tools for reading, writing, and editing files, so the agent can offload context instead of holding everything in the prompt.
- **Subagents:** the main agent can delegate isolated subtasks to subagents, keeping their context separate.
- **Context management:** large tool outputs and intermediate results can be stored in files to keep the context window manageable.

## Open questions

- How does it compare with building the same loop directly on LangGraph?
- How well does the human-in-the-loop approval flow fit with its tools?
