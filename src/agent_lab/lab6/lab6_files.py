from pathlib import Path
import time
from contextlib import contextmanager
from dotenv import load_dotenv

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

DATA = Path(__file__).parent / "lab6_data"
REF = DATA / "reference"
NOTES = DATA / "notes"
REF.mkdir(parents=True, exist_ok=True)
NOTES.mkdir(parents=True, exist_ok=True)

ref_file = REF / "python.md"
if not ref_file.exists():
    ref_file.write_text("""\
# Python Cheat Sheet

- `with` is shorthand for try/finally: cleanup always runs, even on error.
- `finally` runs before the function actually exits (via return or raise).
- `raise` exits the function immediately; the caller catches it with try/except.
- `@contextmanager`: code before `yield` = enter, code after `yield` = exit.
""", encoding="utf-8")


@contextmanager
def timer(name):
    start = time.perf_counter()
    try:
        yield start
    finally:
        czas = time.perf_counter() - start
        print(f"{name}: {czas:.2f}s")


SYSTEM_PROMPT = """You are a study assistant.
Files:
- /reference/ : the user's cheat sheets. Read-only by design. Never suggest changing permissions; offer to save to /notes/ instead.
- /notes/ : your persistent notes. Read an existing file before overwriting it, and prefer appending.
- anything else : scratch space, lost when the conversation ends.
"""

agent = create_deep_agent(
    model="anthropic:claude-haiku-5-5",
    system_prompt=SYSTEM_PROMPT,
    checkpointer=MemorySaver(),
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/reference/": FilesystemBackend(
                root_dir=str(REF),
                virtual_mode=True,
            ),
            "/notes/": FilesystemBackend(
                root_dir=str(NOTES),
                virtual_mode=True,
            ),
        },
    ),
    permissions=[
         FilesystemPermission(
            operations=["write"],
            paths=["/reference/**"],
            mode="deny",
        )
    ],
)


def ask(text, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    with timer(f"[{thread_id}]"):
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config=config)
    print(result["messages"][-1].text, "\n")


ask("What does my cheat sheet say about finally?", "t1")
ask("Save a short note about finally to /notes/finally.md, and a draft of quiz questions to /scratch.md.", "t1")
ask("Add a point about pathlib to /reference/python.md.", "t1")
ask("What files can you see? Read /notes/finally.md and /scratch.md.", "t2")  # NEW THREAD