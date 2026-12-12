"""Lab 9: your own skill in SKILL.md, loaded on demand (progressive disclosure).

A tiny study helper with two skills:
  - flashcards     (READY, written by this script into lab9_skills/flashcards/)
  - commit-message (YOURS, TODO 1: you write lab9_skills/commit-message/SKILL.md)

Three questions, each in a fresh thread. For each one the script prints which
SKILL.md the model read, input tokens per model call, and an automatic check
of the answer (plain Python, not the model judging itself).

Your job: TODO 1-2. Everything else is ready.
Run: uv run python src/agent_lab/lab9/lab9_skills.py   (Haiku 5.5, ~1 cent)
"""

import re
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()
MODEL = "anthropic:claude-haiku-5-5"
SKILLS_DIR = Path(__file__).parent / "lab9_skills"

# READY: the flashcards skill. Read it, then write yours in the same shape.
FLASHCARDS_SKILL = """\
---
name: flashcards
description: Turn a topic into study flashcards. Use when the user asks for flashcards, fiszki or quiz cards.
---

# Flashcards

1. Make exactly 3 cards, no more.
2. Each card is two lines: `Q: <question>` and `A: <answer>`, answer at most 15 words.
3. Put one empty line between cards.
4. End with the line `#fiszki`.
"""

# TODO 1: create lab9_skills/commit-message/SKILL.md yourself (in your editor, not in Python).
#   Frontmatter: name (must equal the folder name) and a description that says WHEN to use it.
#   Body: the rules below, in your own words. The check at the end tests exactly these:
#     - subject line: imperative ("Add", not "Added"), at most 50 characters, no period at the end
#     - one empty line after the subject
#     - body: 2-4 bullet lines starting with "- "
#     - last line: "Learned: <one sentence>"

QUESTIONS = [
    ("commit", "Write a commit message for today's work: I added lab 9 with two skills, "
               "flashcards and commit-message, and a check that tests the answers."),
    ("flashcards", "Make me flashcards about Python generators."),
    ("none", "What is the capital of Portugal? One word."),
]


def check(kind: str, text: str) -> dict[str, bool]:
    lines = text.strip().splitlines()
    if kind == "commit":
        if "```" in text:
            text = text.split("```")[1]
        lines = text.strip().splitlines()
        subject = lines[0] if lines else ""
        return {
            "subject <= 50 chars": 0 < len(subject) <= 50,
            "no period at end": not subject.endswith("."),
            "empty line after subject": len(lines) > 1 and lines[1].strip() == "",
            "2-4 bullets": 2 <= sum(l.startswith("- ") for l in lines) <= 4,
            "ends with Learned:": lines[-1].startswith("Learned:") if lines else False,
        }
    if kind == "flashcards":
        return {
            "exactly 3 Q: lines": sum(l.startswith("Q:") for l in lines) == 3,
            "ends with #fiszki": lines[-1].strip() == "#fiszki" if lines else False,
        }
    return {"short answer": len(text.split()) <= 5}


def run(agent) -> None:
    for i, (kind, text) in enumerate(QUESTIONS, 1):
        config = {"configurable": {"thread_id": f"lab9-{i}"}}
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
        if i == 1:
            state = agent.get_state(config).values  # skills_metadata is private state, not in invoke() output
            names = [s["name"] for s in state.get("skills_metadata", [])]
            print(f"Skills the model sees in its system prompt: {names}")
        print(f"\n── Q{i} ({kind}): {text[:70]}")
        read = []
        for m in result["messages"]:
            if m.type == "ai":
                u = m.usage_metadata or {}
                print(f"   model call: input {u.get('input_tokens', 0):>6,} | output {u.get('output_tokens', 0):>4,}"
                      f" | tools: {[tc['name'] for tc in m.tool_calls]}")
                read += [tc["args"].get("file_path", "") for tc in m.tool_calls if tc["name"] == "read_file"]
        skills_read = [p for p in read if p.endswith("SKILL.md")]
        print(f"   📖 SKILL.md read: {skills_read or 'none'}")
        answer = result["messages"][-1].text
        print("   💬 " + answer.strip().replace("\n", "\n      "))
        for name, ok in check(kind, answer).items():
            print(f"   {'✅' if ok else '❌'} {name}")


def write_ready_skill() -> None:
    path = SKILLS_DIR / "flashcards" / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(FLASHCARDS_SKILL)
    if not (SKILLS_DIR / "commit-message" / "SKILL.md").exists():
        raise SystemExit(f"TODO 1: create {SKILLS_DIR / 'commit-message' / 'SKILL.md'}")


# The backend maps "/" to SKILLS_DIR, so the model sees /flashcards/SKILL.md, /commit-message/SKILL.md
backend = FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True)

# TODO 2: create_deep_agent(...) with MODEL, backend, a checkpointer and skills=[<source path>]
#   Hint: the source is a path INSIDE the backend that contains skill folders. Here that's the root.
agent = create_deep_agent(
    model=MODEL,
    backend=backend,
    checkpointer=MemorySaver(),
    skills=["/"]
)


if __name__ == "__main__":
    write_ready_skill()
    if agent is None:
        raise SystemExit("Fill in TODO 2")
    run(agent)

# Look at the output and tell me:
#   1. Q1-Q3: which SKILL.md did the model read in each? Did Q3 read any?
#   2. Compare the input tokens of the FIRST call in Q1 and Q3. Why are they almost the same,
#      even though Q1 then used a whole skill?
#   3. Did your commit-message pass all 5 checks? If not: fix the SKILL.md, not the Python.
#
# Experiments (pick at least one, 5 min each):
#   A. Delete the `description:` line from your SKILL.md and run again. Is the skill still listed?
#      Then look at the terminal warnings. (Put it back after.)
#   B. Rewrite the description so it does NOT say when to use it (e.g. "Commit rules").
#      Does Q1 still read the skill?
#   C. Pin it: add "pinned_skills": ["commit-message"] to the invoke input for Q3.
#      What lands in the messages, and does the model now try to write a commit message?
