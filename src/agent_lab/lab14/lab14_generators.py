"""Lab 14: generators and yield on top of an agent stream.

A small "city facts" agent with two tools. Instead of printing inside agent.stream(...),
you wrap the stream in YOUR OWN generator that yields simple events:
    ("tool_call", name, args)      the model decided to call a tool
    ("tool_result", name, preview) the tool finished
    ("answer", text)               the final answer
and a @contextmanager stopwatch with exactly one yield.

Three runs:
  R1: full run, print every event as it arrives (streaming)
  R2: same question, but `break` after the FIRST tool_call event (laziness: does the tool still run?)
  R3: the stopwatch around a block that raises (does the "after yield" part still run?)
At the end: automatic checks (plain Python, not the model judging itself).

Your job: TODO 1-3. Everything else is ready.
Run: uv run python src/agent_lab/lab14/lab14_generators.py
Cost: Haiku 5.5, ~1 cent
"""

import inspect
import time
from contextlib import contextmanager

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

load_dotenv()
MODEL = "anthropic:claude-haiku-5-5"

POPULATION = {"warsaw": 1_860_000, "krakow": 800_000, "gdansk": 486_000}
TOOL_RUNS: list[str] = []   # every real tool execution lands here
TIMES: list[float] = []     # every finished stopwatch lands here


@tool
def get_population(city: str) -> str:
    """Return the population of a Polish city (lowercase, no diacritics, e.g. 'krakow')."""
    TOOL_RUNS.append(f"get_population:{city}")
    return str(POPULATION.get(city.lower(), "unknown"))


@tool
def compare(a: int, b: int) -> str:
    """Return how many times bigger a is than b, rounded to 1 decimal."""
    TOOL_RUNS.append("compare")
    return f"{a / b:.1f}"


agent = create_deep_agent(
    model=MODEL,
    tools=[get_population, compare],
    system_prompt="Answer in one sentence. Always use the tools for numbers, never guess.",
)

QUESTION = "How many times bigger is Warsaw than Gdansk by population?"


# ---------- ready helpers ----------

def messages_of(update) -> list:
    """Messages from one node update of stream_mode='updates' (some nodes send None)."""
    if not isinstance(update, dict):
        return []
    msgs = update.get("messages") or []
    msgs = getattr(msgs, "value", msgs)   # langgraph may wrap it in Overwrite(...)
    return msgs if isinstance(msgs, list) else [msgs]


def _text(msg) -> str:
    if isinstance(msg.content, str):
        return msg.content
    return "".join(b.get("text", "") for b in msg.content if isinstance(b, dict))


def describe(msg) -> list[tuple]:
    """One message -> 0..n events. An AIMessage can hold several tool calls."""
    if isinstance(msg, AIMessage) and msg.tool_calls:
        return [("tool_call", tc["name"], tc["args"]) for tc in msg.tool_calls]
    if isinstance(msg, ToolMessage):
        return [("tool_result", msg.name, _text(msg)[:60])]
    if isinstance(msg, AIMessage) and _text(msg).strip():
        return [("answer", _text(msg).strip())]
    return []


# ---------- your part ----------

# TODO 1: a GENERATOR that streams events for one question.
#   - call agent.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates")
#   - every chunk is a dict {node_name: update}
#   - for every message in messages_of(update), yield every event from describe(msg)
#   Hint: 3-4 nested for loops with yield at the bottom. Bonus: replace the innermost loop with `yield from`.
def events(question: str):
    result = agent.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates")
    for chunk in result:
        for node, body in chunk.items():
            for msg in messages_of(body):
                for ev in describe(msg):
                    yield ev


# TODO 2: a stopwatch context manager with exactly ONE yield.
#   - before yield: remember time.perf_counter()
#   - after yield: compute elapsed seconds, append to TIMES, print f"[{label}] {elapsed:.2f}s"
#   - the "after" part must run even if the block inside `with` raises -> where does try/finally go?
@contextmanager
def stopwatch(label: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        TIMES.append(elapsed)
        print(f"[{label}] {elapsed:.2f}s")


def run() -> dict:
    out: dict = {}

    # R1: full run, events printed as they arrive
    print("\n=== R1: full stream ===")
    gen = events(QUESTION)
    out["is_generator"] = inspect.isgenerator(gen)
    out["runs_before_next"] = len(TOOL_RUNS)          # nothing should have happened yet
    with stopwatch("R1"):
        r1 = []
        for ev in gen:
            print("  ", ev)
            r1.append(ev)
    out["r1"] = r1
    out["r1_tool_runs"] = len(TOOL_RUNS)

    # R2: stop after the first tool_call
    print("\n=== R2: break after first tool_call ===")
    TOOL_RUNS.clear()
    r2 = []
    # TODO 3: loop over events(QUESTION), append each event to r2, print it,
    #         and `break` as soon as you see the first event whose kind is "tool_call".
    evs = events(QUESTION)
    for ev in evs:
        r2.append(ev)
        print(ev)
        if ev[0] == "tool_call":
            break

    out["r2"] = r2
    out["r2_tool_runs"] = len(TOOL_RUNS)

    # R3: stopwatch must record time even when the block raises
    print("\n=== R3: stopwatch + exception ===")
    before = len(TIMES)
    try:
        with stopwatch("R3"):
            raise ValueError("boom")
    except ValueError:
        pass
    out["r3_recorded"] = len(TIMES) == before + 1
    return out


def checks(o: dict) -> dict[str, bool]:
    kinds = [e[0] for e in o["r1"]]
    answer = next((e[1] for e in reversed(o["r1"]) if e[0] == "answer"), "")
    return {
        "C1 events() returns a generator": o["is_generator"],
        "C2 nothing runs before the first next()": o["runs_before_next"] == 0,
        "C3 R1: tool_call comes before answer": "tool_call" in kinds and "answer" in kinds
        and kinds.index("tool_call") < kinds.index("answer"),
        "C4 R1: tools really ran and answer has 3.8": o["r1_tool_runs"] >= 2 and "3.8" in answer,
        "C5 R2: stopped at the first tool_call": bool(o["r2"]) and o["r2"][-1][0] == "tool_call",
        "C6 R2: break means the tool never ran": o["r2_tool_runs"] == 0,
        "C7 R3: stopwatch recorded time despite the exception": o["r3_recorded"],
    }


if __name__ == "__main__":
    result = run()
    print("\n=== Checks ===")
    res = checks(result)
    for name, ok in res.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"{sum(res.values())}/{len(res)}")
