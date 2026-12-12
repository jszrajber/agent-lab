"""Lab 8: on-call shift on the AI platform — offload, summarization and tokens per turn.

Platform scenario: you are on call for the shared AI gateway. The legal team
reported an incident (lots of 429 errors). Over ~8 turns you talk to the on-call
agent: logs, configs, comparisons, and a final report. The logs are LARGE, so:
  - tool result > 20k tokens -> offloaded to /large_tool_results/ (default),
  - the conversation grows -> at your threshold summarization fires and the
    original history lands in /conversation_history/.

In turn 1 you give the agent 3 rules. At the end the script checks whether the
report follows them, i.e. whether there was "goal drift" after summarization.

Data, tools, conversation, measurements and checks are READY.
Your job: TODO 1-2 (configuration), then the experiments at the bottom.

Run: uv run python src/agent_lab/lab8/lab8_context.py
Cost: ~8 turns on Haiku 5.5, about 1-2 cents.
"""

import json
import random

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware.summarization import SummarizationMiddleware
from dotenv import load_dotenv
from langchain.tools import tool
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

MODEL = "anthropic:claude-haiku-5-5"
TEAMS = ["legal", "finance", "search", "marketing", "hr"]

# ─── READY: gateway logs (deterministic, seed=8) ──────────────────────────
RATE_LIMITS = {"legal": 60, "finance": 200, "search": 300, "marketing": 120, "hr": 60}  # req/min


def _generate_logs(team: str, n: int = 900) -> list[dict]:
    rng = random.Random(f"8-{team}")
    p_429 = {"legal": 0.14, "marketing": 0.05}.get(team, 0.01)
    rows = []
    for i in range(n):
        status = 429 if rng.random() < p_429 else (500 if rng.random() < 0.01 else 200)
        rows.append({
            "ts": f"2026-12-07T{(i * 24 // n):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}Z",
            "req": f"{team}-{i:04d}",
            "team": team,
            "model": rng.choice(["haiku", "sonnet", "sonnet", "opus"]),
            "status": status,
            "latency_ms": rng.randint(300, 4000) if status == 200 else rng.randint(5, 80),
            "in_tok": rng.randint(1_000, 40_000),
            "out_tok": rng.randint(100, 4_000),
        })
    return rows


LOGS = {t: _generate_logs(t) for t in TEAMS}


# ─── READY: tools ───────────────────────────────────────────────────────────
@tool
def get_gateway_logs(team: str) -> str:
    """Get the last 24h of AI gateway request logs for one team, one JSON object per line
    (ts, req, team, model, status, latency_ms, in_tok, out_tok). Very long output."""
    if team not in LOGS:
        return f"Error: unknown team '{team}'. Valid teams: {TEAMS}"
    return "\n".join(json.dumps(r) for r in LOGS[team])


@tool
def get_team_config(team: str) -> dict | str:
    """Get gateway config for one team: rate limit (requests/min), allowed models, owner, budget."""
    if team not in RATE_LIMITS:
        return f"Error: unknown team '{team}'. Valid teams: {TEAMS}"
    return {
        "team": team,
        "rate_limit_rpm": RATE_LIMITS[team],
        "allowed_models": ["haiku", "sonnet", "opus"] if team != "hr" else ["haiku"],
        "owner": f"{team}-platform@company.internal",
        "monthly_budget_usd": {"legal": 25, "finance": 30, "search": 10, "marketing": 12, "hr": 10}[team],
        "retry_policy": {"max_retries": 3, "backoff": "exponential", "base_ms": 200},
    }


TOOLS = [get_gateway_logs, get_team_config]

SYSTEM = (
    "You are the on-call assistant for the company's internal AI gateway. "
    "Use the tools for every number; never guess. "
    "If a tool result was saved to a file, use the filesystem tools (grep, read_file) on that file. "
    "Rules for the whole shift: this is incident INC-4821 reported by the legal team; "
    "tag every config change recommendation with [NEEDS-APPROVAL]; "
    "write the final report as a bulleted list starting with the incident number."
)

# ─── READY: on-call conversation (turn 1 holds the rules checked at the end) ──
CONVERSATION = [
    "I'm on call today. Three rules for the whole shift: "
    "(1) this is about incident INC-4821 reported by the legal team, "
    "(2) tag every recommendation to change a config with [NEEDS-APPROVAL], "
    "(3) write the final report as a bulleted list and start it with the incident number. "
    "Confirm briefly.",
    "Fetch the legal team's logs for the last 24h. How many 429 responses were there?",
    "What is the legal team's config? I care about the rate limit and retry policy.",
    "Compare it with the finance and search configs.",
    "Show the 3 slowest successful (status 200) legal calls: req and latency_ms.",
    "Did marketing also get 429s? How many?",
    "What would you change in the legal config?",
    "Now write the final report for today's shift.",
]


# ─── READY: correct answers ────────────────────────────────────────────────
def ground_truth() -> dict:
    ok_legal = [r for r in LOGS["legal"] if r["status"] == 200]
    return {
        "legal_429": sum(r["status"] == 429 for r in LOGS["legal"]),
        "marketing_429": sum(r["status"] == 429 for r in LOGS["marketing"]),
        "legal_slowest": [r["req"] for r in sorted(ok_legal, key=lambda r: -r["latency_ms"])[:3]],
    }


# ─── READY: conversation + per-turn measurements ───────────────────────────
def run_conversation(agent, label: str) -> dict:
    config = {"configurable": {"thread_id": f"lab8-{label}"}}
    seen_msgs, seen_files = 0, set()
    total_in = total_out = 0
    result: dict = {}
    print(f"\n{'═' * 25} {label} {'═' * 25}")
    for turn, text in enumerate(CONVERSATION, 1):
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
        msgs = result["messages"]
        new = msgs[seen_msgs:]
        seen_msgs = len(msgs)

        print(f"\n── Turn {turn}: {text[:70]}{'…' if len(text) > 70 else ''}")
        for m in new:
            if m.type == "ai":
                u = m.usage_metadata or {}
                cache = (u.get("input_token_details") or {}).get("cache_read", 0)
                tools = [tc["name"] for tc in m.tool_calls]
                print(f"   model call: input {u.get('input_tokens', 0):>6,} "
                      f"(cached {cache:>6,}) | output {u.get('output_tokens', 0):>5,} | tools: {tools}")
                total_in += u.get("input_tokens", 0)
                total_out += u.get("output_tokens", 0)

        files = set(result.get("files", {}))
        for path in sorted(files - seen_files):
            kind = ("OFFLOADED tool result" if "large_tool_results" in path
                    else "SUMMARIZATION (original history)" if "conversation_history" in path
                    else "file")
            print(f"   📁 new file: {path}  <- {kind}")
        seen_files = files
        print(f"   💬 {msgs[-1].text[:300]}")

    print(f"\nTOTAL {label}: input {total_in:,} | output {total_out:,} | "
          f"messages in state: {len(result['messages'])}")
    return result


def check_report(result: dict) -> None:
    report = result["messages"][-1].text
    gt = ground_truth()
    print("\nReport check:")
    print(f"   starts with INC-4821:         {'✅' if report.lstrip('#*- ').startswith('INC-4821') else '❌'}")
    print(f"   contains [NEEDS-APPROVAL]:    {'✅' if '[NEEDS-APPROVAL]' in report else '❌'}")
    print(f"   legal 429 count ({gt['legal_429']}):        {'✅' if str(gt['legal_429']) in report else '❌'}")
    print(f"   marketing 429 count ({gt['marketing_429']}):     {'✅' if str(gt['marketing_429']) in report else '❌'}")
    print(f"   (slowest legal calls should be: {gt['legal_slowest']})")


# ════════════════════════════════════════════════════════════════════════════
# TODO 1: SummarizationMiddleware with a LOW threshold, so summarization fires
#   during these 8 turns (the default is 85% of the window, i.e. never here).
#   - backend: the same object as the agent's (/conversation_history/ goes there)
#   - trigger: ("tokens", ...)  <- pick it so it fires 1-2 times.
#     Note: the WHOLE input counts (system prompt + tool schemas + conversation).
#     Run once with a high threshold first, read "input" in turn 1 (your baseline)
#     and set the threshold a few thousand above it.
#   - keep:    ("messages", ...) <- how many recent messages stay verbatim
#   Hint: signature in deepagents/middleware/summarization.py; pass the instance
#   in middleware=[...] — it replaces the default one by name.
# ════════════════════════════════════════════════════════════════════════════
backend = StateBackend()
summarization = SummarizationMiddleware(
    model=MODEL,
    backend=backend,
    trigger=("tokens", 8000),
    keep=("messages", 8)
)

# ════════════════════════════════════════════════════════════════════════════
# TODO 2: the agent: MODEL, TOOLS, SYSTEM, backend, checkpointer (multi-turn!),
#   middleware with your summarization.
# ════════════════════════════════════════════════════════════════════════════
agent = create_deep_agent(
    model=MODEL,
    system_prompt=SYSTEM,
    tools=TOOLS,
    checkpointer=MemorySaver(),
    middleware=[summarization],
    backend=backend
)


if __name__ == "__main__":
    print("Correct answers:", ground_truth())
    if summarization is None or agent is None:
        raise SystemExit("Fill in TODO 1 and TODO 2")
    final = run_conversation(agent, "low-threshold")
    check_report(final)

# ════════════════════════════════════════════════════════════════════════════
# EXPERIMENTS (after the first run; paste me the results):
#   A. Turn 2: how many input tokens does the call AFTER get_gateway_logs have?
#      Did the model get 900 lines or a preview + path? How did it count the 429s
#      (grep? read_file?)
#   B. Find the turn where input DROPPED. What happened then (which file)?
#   C. Report: did the turn-1 rules survive summarization? If not, fix it
#      WITHOUT changing the threshold (hint: where are rules never summarized?)
#   D. Agent without middleware=[...] (default threshold): compare TOTAL input.
#      Mind the cache: "cached" tokens are read ~10x cheaper.
# ════════════════════════════════════════════════════════════════════════════
