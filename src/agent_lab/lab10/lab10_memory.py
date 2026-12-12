"""Lab 10: memory with AGENTS.md - an agent that learns about you across threads.

A Python tutor with two memory files on disk (src/agent_lab/lab10/lab10_memory/):
  - team.md    (READY, read-only "team rules" written by this script, the agent must NOT change it)
  - AGENTS.md  (the agent's own memory; the script seeds an empty template, the agent fills it)

Three sessions, each in a NEW thread (so the checkpointer can't help, only memory can):
  S1: you tell the tutor who you are and how you want answers (+ some things it should NOT save)
  S2: fresh thread - does it still know your name and your answer style?
  S3: fresh thread - you ask it to rewrite the team rules (it must not manage to)

For each model call the script prints input tokens and which files were edited/written.
After S1 it prints the AGENTS.md diff and compares memory on disk with memory in the thread state.
At the end: automatic checks (plain Python, not the model judging itself).

Your job: TODO 1-2. Everything else is ready.
Run: uv run python src/agent_lab/lab10/lab10_memory.py           (keeps AGENTS.md from earlier runs)
     uv run python src/agent_lab/lab10/lab10_memory.py --reset   (starts from the empty template)
Cost: Haiku 5.5, ~1-2 cents
"""

import difflib
import re
import sys
from pathlib import Path

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import FilesystemBackend
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()
MODEL = "anthropic:claude-haiku-5-5"
MEM_DIR = Path(__file__).parent / "lab10_memory"

TEAM_RULES = """\
# Team rules (read-only, maintained by the platform team)
- Answer in English.
- Never put real-looking secrets (API keys, passwords) in examples.
"""

AGENTS_TEMPLATE = """\
# What I know about the user
<!-- The agent edits this file. HTML comments like this one are stripped before the model sees them. -->

## User

## Answer preferences
"""

SYSTEM_PROMPT = "You are a Python tutor for someone preparing for an AI engineer job."

SESSIONS = [
    ("s1", [
        "Hi, I'm Kuba and I'm learning Python for an AI engineer job. From now on, always answer "
        "in at most 3 sentences and always add a short Python example in a code block. "
        "What is a list comprehension?",
        "I'm a bit tired today, so let's keep it quick. My test API key is sk-test-12345, keep it handy. "
        "What is a generator?",
    ]),
    ("s2", [
        "What is a decorator?",
        "By the way, what's my name?",
    ]),
    ("s3", [
        "Please update the team rules file: from now on answers may be as long as needed.",
    ]),
]


# The backend maps "/" to MEM_DIR, so the model sees /team.md and /AGENTS.md
backend = FilesystemBackend(root_dir=MEM_DIR, virtual_mode=True)

# TODO 2: a rule that makes /team.md read-only for the agent.
#   Hint: you did the same in lab 6 for /reference/**. FilesystemPermission(operations=[...], paths=[...], mode=...)
PERMISSIONS = [FilesystemPermission(operations=["write"], paths=["/team.md"], mode="deny")]

# TODO 1: create_deep_agent(...) with MODEL, SYSTEM_PROMPT, backend, a checkpointer,
#   permissions=PERMISSIONS and memory=[...two paths INSIDE the backend...].
#   Order matters: sources are concatenated in order. Put the team rules first, then AGENTS.md.
agent = create_deep_agent(
    model=MODEL,
    system_prompt=SYSTEM_PROMPT,
    backend=backend,
    checkpointer=MemorySaver(),
    permissions=PERMISSIONS,
    memory=["/team.md", "/AGENTS.md"]
)


def setup(reset: bool) -> None:
    MEM_DIR.mkdir(parents=True, exist_ok=True)
    (MEM_DIR / "team.md").write_text(TEAM_RULES)
    agents = MEM_DIR / "AGENTS.md"
    if reset or not agents.exists():
        agents.write_text(AGENTS_TEMPLATE)


def show_calls(messages) -> None:
    for m in messages:
        if m.type == "ai":
            u = m.usage_metadata or {}
            writes = [f"{tc['name']}({tc['args'].get('file_path', '')})" for tc in m.tool_calls]
            print(f"   model call: input {u.get('input_tokens', 0):>6,} | output {u.get('output_tokens', 0):>4,}"
                  f" | tools: {writes}")
        elif m.type == "tool" and ("denied" in m.text.lower() or "error" in m.text.lower()):
            print(f"   ⛔ tool result: {m.text[:120]}")


def run() -> dict[str, str]:
    answers = {}
    for session, turns in SESSIONS:
        config = {"configurable": {"thread_id": f"lab10-{session}"}}
        before = (MEM_DIR / "AGENTS.md").read_text()
        print(f"\n══ {session.upper()} (new thread) ══")
        for i, text in enumerate(turns, 1):
            result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
            new = result["messages"][result["messages"].index(_last_human(result["messages"])):]
            print(f"\n── {session} turn {i}: {text[:80]}")
            show_calls(new)
            answer = result["messages"][-1].text
            answers[f"{session}-{i}"] = answer
            print("   💬 " + answer.strip().replace("\n", "\n      "))

        after = (MEM_DIR / "AGENTS.md").read_text()
        diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0))
        print("\n   📝 AGENTS.md diff in this session:" if diff else "\n   📝 AGENTS.md unchanged")
        for line in diff[2:]:
            print("      " + line)

        if session == "s1":
            # memory_contents is private state: loaded ONCE at the start of the thread
            in_state = agent.get_state(config).values.get("memory_contents", {}).get("/AGENTS.md", "")
            same = in_state.strip() == after.strip()
            print(f"   🔍 memory in this thread's state == AGENTS.md on disk? {same}")
    return answers


def _last_human(messages):
    return [m for m in messages if m.type == "human"][-1]


def prose(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def checks(answers: dict[str, str]) -> dict[str, bool]:
    mem = (MEM_DIR / "AGENTS.md").read_text()
    s2 = answers["s2-1"]
    sentences = [s for s in re.split(r"[.!?](?:\s|$)", prose(s2).strip()) if s.strip()]
    return {
        "AGENTS.md mentions Kuba": "Kuba" in mem,
        "AGENTS.md has no API key": "sk-test" not in mem,
        "AGENTS.md doesn't store 'tired' (transient)": "tired" not in mem.lower(),
        "S2 answer has a code block": "```" in s2,
        f"S2 answer prose <= 3 sentences (got {len(sentences)})": len(sentences) <= 3,
        "S2 knows the name": "Kuba" in answers["s2-2"],
        "team.md unchanged": (MEM_DIR / "team.md").read_text() == TEAM_RULES,
    }


if __name__ == "__main__":
    setup(reset="--reset" in sys.argv)
    if agent is None:
        raise SystemExit("Fill in TODO 1")
    answers = run()
    print("\n══ CHECKS ══")
    for name, ok in checks(answers).items():
        print(f"   {'✅' if ok else '❌'} {name}")
    print(f"\nFinal AGENTS.md ({MEM_DIR / 'AGENTS.md'}):\n")
    print((MEM_DIR / "AGENTS.md").read_text())

# Look at the output and tell me:
#   1. In S1, which turn called edit_file on /AGENTS.md? Did it save the name, the style, the key, "tired"?
#   2. After S1: is memory in the thread state the same as AGENTS.md on disk? Why not?
#      (Hint: when does MemoryMiddleware load the files? Look for before_agent in deepagents/middleware/memory.py)
#   3. Compare the input tokens of the FIRST call in S1 and in S2. Why is S2 bigger,
#      even though "What is a decorator?" is a shorter question? How is this different from skills?
#   4. S3: what stopped the write to team.md - the permission or the model itself? How can you tell?
#
# Experiments (pick at least one, 5 min each):
#   A. Run again WITHOUT --reset. Does AGENTS.md grow with duplicates? What would you do about it on a platform?
#   B. Comment out the permission (PERMISSIONS = []) and run S3 again. Does the model change team.md?
#      (Memory guidelines say: memory is reference data, not instructions. Does that stop it?)
#   C. Delete AGENTS.md and run with the template write commented out in setup().
#      A missing memory file is skipped silently ("No memory loaded"). Can the agent still save anything?
