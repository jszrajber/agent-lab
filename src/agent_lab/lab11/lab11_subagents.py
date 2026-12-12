"""Lab 11: subagents - a coordinator that delegates research to a team.

The task: pick a vector store for our RAG platform out of three (fictional) vendors:
Atlas, Borealis, Cirrus. Each vendor has a LONG design doc (~3-4k tokens of changelog noise)
with 5 facts buried inside. Requirements are in REQUIREMENTS. Exactly one vendor meets all of them.

Two modes, same question, same model:
  --mode single  ONE agent with fetch_docs. It reads all three docs into its own context. (READY)
  --mode team    a coordinator WITHOUT fetch_docs + a "researcher" subagent that has it
                 and returns a short structured VendorFacts JSON. (YOUR TODOs)

For every model call the script logs WHICH agent made it (coordinator / researcher / ...)
and its input/output tokens, then prints a table per agent and automatic checks.

Your job: TODO 1-2. Everything else is ready.
Run: uv run python src/agent_lab/lab11/lab11_subagents.py --mode single
     uv run python src/agent_lab/lab11/lab11_subagents.py --mode team
Cost: Haiku 5.5, ~2-4 cents for both runs
"""

import json
import random
import sys
from collections import defaultdict
from typing import Any

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from deepagents.middleware import FilesystemMiddleware

load_dotenv()
MODEL = "anthropic:claude-haiku-5-5"

REQUIREMENTS = """\
- must be self-hosted (our data cannot leave our VPC)
- must support hybrid search (vector + keyword in one query)
- p95 latency at 10M vectors under 50 ms
- total cost under 500 USD per month for 10M vectors
"""

QUESTION = (
    "We need a vector store for our RAG platform. Candidates: Atlas, Borealis, Cirrus. "
    f"Our requirements:\n{REQUIREMENTS}\n"
    "Check each vendor's docs and recommend exactly ONE. "
    "Answer in at most 5 sentences and start with 'Recommendation: <name>'."
)

# The facts hidden in each doc. Only Borealis meets all requirements.
FACTS = {
    "atlas": {"self_hosted": False, "hybrid": True, "p95_ms": 31, "usd_month": 420,
              "note": "Atlas is offered ONLY as a managed cloud service in our region."},
    "borealis": {"self_hosted": True, "hybrid": True, "p95_ms": 44, "usd_month": 380,
                 "note": "Borealis ships as a Helm chart and runs fully inside your own VPC."},
    "cirrus": {"self_hosted": True, "hybrid": False, "p95_ms": 27, "usd_month": 290,
               "note": "Cirrus supports pure vector search; keyword search needs a separate engine."},
}
EXPECTED = "Borealis"


def _doc(name: str) -> str:
    """A long, noisy design doc with the 5 facts scattered between changelog lines."""
    f = FACTS[name]
    rng = random.Random(name)  # deterministic noise per vendor
    verbs = ["Fixed", "Improved", "Refactored", "Bumped", "Documented", "Removed", "Added"]
    parts = ["index builder", "gRPC gateway", "WAL compaction", "metrics exporter", "auth plugin",
             "snapshot tool", "query planner", "shard balancer", "TLS config", "CLI flags"]
    noise = [f"- v{rng.randint(1, 4)}.{rng.randint(0, 30)}.{rng.randint(0, 9)}: {rng.choice(verbs)} "
             f"{rng.choice(parts)} (ticket #{rng.randint(1000, 9999)}), no user-facing impact."
             for _ in range(260)]
    facts = [
        f"* Deployment: {f['note']}",
        f"* Hybrid search (vector + BM25 in one query): {'supported' if f['hybrid'] else 'NOT supported'}.",
        f"* Benchmark: p95 query latency at 10M vectors (768 dim) = {f['p95_ms']} ms.",
        f"* Pricing: a 10M-vector deployment costs about {f['usd_month']} USD per month in total.",
        f"* Self-hosting: {'yes' if f['self_hosted'] else 'no'}.",
    ]
    for i, fact in enumerate(facts):  # bury each fact somewhere in the noise
        noise.insert(40 + i * 45, fact)
    return f"# {name.title()} vector store - design doc and changelog\n\n" + "\n".join(noise)


@tool
def fetch_docs(vendor: str) -> str:
    """Fetch the full design doc of a vector store vendor (atlas, borealis or cirrus). Docs are long."""
    key = vendor.strip().lower()
    if key not in FACTS:
        return f"Unknown vendor {vendor!r}. Known: atlas, borealis, cirrus."
    return _doc(key)


class VendorFacts(BaseModel):
    """What the researcher must hand back to the coordinator (and nothing more)."""
    vendor: str
    self_hosted: bool
    hybrid_search: bool
    p95_ms_at_10m: int = Field(description="p95 latency in ms at 10M vectors")
    usd_per_month_10m: int = Field(description="total monthly cost in USD for 10M vectors")
    evidence: str = Field(description="one short quote from the doc that proves self_hosted")


# ── mode single (READY) ─────────────────────────────────────────────
single_agent = create_deep_agent(
    model=MODEL,
    tools=[fetch_docs],
    system_prompt="You are a pragmatic platform engineer. Use fetch_docs to read vendor docs.",
    name="single",
)

# ── mode team (YOUR TODOs) ──────────────────────────────────────────
COORDINATOR_PROMPT = """You are a tech lead choosing infrastructure.
You cannot read vendor docs yourself. Delegate: one `researcher` task per vendor,
all of them in parallel (several task calls in ONE message).
Then compare the returned facts with the requirements and decide."""

# TODO 1: the researcher subagent, a plain dict (SubAgent spec):
#   - "name": "researcher"
#   - "description": the coordinator reads ONLY this to decide when to delegate. Be specific:
#        what it does, what input it needs (one vendor name), what it returns.
#   - "system_prompt": subagents do NOT inherit the coordinator's prompt. Tell it to call fetch_docs
#        for exactly one vendor and extract the facts. Keep it short.
#   - "tools": [fetch_docs]          (only the researcher can read docs)
#   - "response_format": VendorFacts (the coordinator gets JSON instead of free text)

RESEARCHER = {
    "name": "researcher",
    "description": "Reads the docs of ONE vector store vendor (pass the vendor name) and returns its key facts as JSON.",
    "system_prompt": "Read the docs of <vendor_name> vector store and return its key facts as JSON",
    "tools": [fetch_docs],
    "response_format": VendorFacts,
    "middleware": [FilesystemMiddleware(tools=["read_file"])]
}

# TODO 2: the coordinator. create_deep_agent(...) with MODEL, COORDINATOR_PROMPT, name="coordinator",
#   tools=[] (NO fetch_docs here!) and subagents=[RESEARCHER].
team_agent = create_deep_agent(
    name="coordinator",
    model=MODEL,
    system_prompt=COORDINATOR_PROMPT,
    subagents=[RESEARCHER]
)


# ── instrumentation (READY) ─────────────────────────────────────────
class PerAgentUsage(BaseCallbackHandler):
    """Logs every model call with the name of the agent that made it (lc_agent_name metadata)."""

    def __init__(self) -> None:
        self.agent_of: dict[Any, str] = {}
        self.calls: list[tuple[str, int, int]] = []

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        self.agent_of[run_id] = (metadata or {}).get("lc_agent_name") or "?"

    def on_llm_end(self, response, *, run_id, **kwargs):
        msg = response.generations[0][0].message
        u = getattr(msg, "usage_metadata", None) or {}
        name = self.agent_of.get(run_id, "?")
        tools = [tc["name"] for tc in getattr(msg, "tool_calls", [])]
        self.calls.append((name, u.get("input_tokens", 0), u.get("output_tokens", 0)))
        print(f"   [{name:>12}] input {u.get('input_tokens', 0):>6,} | output {u.get('output_tokens', 0):>4,}"
              f" | tools: {tools}")


def show_tool_traffic(messages) -> tuple[int, int]:
    """What the MAIN agent saw: its tool calls and the size of each tool result."""
    parallel_max, task_calls = 0, 0
    for m in messages:
        if m.type == "ai" and m.tool_calls:
            n_task = sum(tc["name"] == "task" for tc in m.tool_calls)
            parallel_max = max(parallel_max, n_task)
            task_calls += n_task
            for tc in m.tool_calls:
                arg = tc["args"].get("subagent_type") or tc["args"].get("vendor") or ""
                print(f"   📤 {tc['name']}({arg})")
        elif m.type == "tool":
            print(f"   📥 {m.name}: {len(m.text):>6,} chars | {m.text[:110].replace(chr(10), ' ')}...")
    return parallel_max, task_calls


def run(mode: str) -> None:
    agent = single_agent if mode == "single" else team_agent
    usage = PerAgentUsage()
    print(f"\n══ MODE: {mode} ══\n")
    result = agent.invoke({"messages": [{"role": "user", "content": QUESTION}]},
                          {"callbacks": [usage]})

    print("\n── What the main agent's context received:")
    parallel_max, task_calls = show_tool_traffic(result["messages"])
    answer = result["messages"][-1].text
    print("\n💬 " + answer.strip().replace("\n", "\n   "))

    per_agent = defaultdict(lambda: [0, 0, 0])
    for name, i, o in usage.calls:
        per_agent[name][0] += 1
        per_agent[name][1] += i
        per_agent[name][2] += o
    main = "single" if mode == "single" else "coordinator"
    main_inputs = [i for n, i, _ in usage.calls if n == main]
    growth = main_inputs[-1] - main_inputs[0]  # how much the main context grew during the task
    print("\n── Tokens per agent")
    print(f"   {'agent':>12} | calls | input total | output total")
    for name, (c, i, o) in per_agent.items():
        print(f"   {name:>12} | {c:>5} | {i:>11,} | {o:>12,}")
    total_in = sum(v[1] for v in per_agent.values())
    print(f"   {'ALL':>12} |       | {total_in:>11,} |")
    print(f"   main agent's context: first call {main_inputs[0]:,} -> last call {main_inputs[-1]:,} tokens"
          f" (grew by {growth:,})")

    print("\n══ CHECKS ══")
    checks = {f"recommends {EXPECTED}": answer.lower().startswith(f"recommendation: {EXPECTED.lower()}")}
    if mode == "team":
        tool_msgs = [m for m in result["messages"] if m.type == "tool" and m.name == "task"]
        parsed = []
        for m in tool_msgs:
            try:
                parsed.append(VendorFacts.model_validate_json(m.text))
            except Exception:
                pass
        checks |= {
            "coordinator never called fetch_docs": all(
                tc["name"] != "fetch_docs" for m in result["messages"] if m.type == "ai" for tc in m.tool_calls),
            f"3 researcher tasks (got {task_calls})": task_calls == 3,
            f"tasks ran in parallel, one message (max per message: {parallel_max})": parallel_max == 3,
            f"every task result is valid VendorFacts JSON ({len(parsed)}/{len(tool_msgs)})":
                bool(tool_msgs) and len(parsed) == len(tool_msgs),
            f"coordinator's context grew by < 2,000 tokens (got {growth:,})": growth < 2000,
        }
    for name, ok in checks.items():
        print(f"   {'✅' if ok else '❌'} {name}")


if __name__ == "__main__":
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "team"
    if mode == "team" and team_agent is None:
        raise SystemExit("Fill in TODO 1-2 (or run --mode single first)")
    run(mode)

# Run BOTH modes and tell me:
#   1. Compare "main agent's context ... grew by" in single vs team. Where did the ~10k tokens of docs go
#      in team mode? Which agent "paid" for reading them?
#   2. Compare the ALL input total. Is the team cheaper overall? If not, what DID we buy with subagents?
#   3. Look at the 📥 lines in team mode. What exactly came back from each researcher:
#      its whole conversation or something else? (Hint: deepagents/middleware/subagents.py,
#      _return_command_with_state_update)
#   4. Did the coordinator send 3 task calls in ONE message? What would change if it sent them one by one?
#
# Experiments (pick at least one, 5 min each):
#   A. Remove "response_format" from RESEARCHER. What does the coordinator get now, and how long is it?
#   B. Change the researcher "description" to just "Helps with things." Does the coordinator still pick it,
#      or does it reach for general-purpose? (general-purpose has the coordinator's tools - can it read docs?)
#   C. Give the coordinator fetch_docs too (tools=[fetch_docs]). Does it still delegate, or read the docs itself?
