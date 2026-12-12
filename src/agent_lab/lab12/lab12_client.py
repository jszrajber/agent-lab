"""Lab 12, part 2: the CLIENT. It talks to the agent running in `langgraph dev` over HTTP.

This script has no agent, no model and no checkpointer. Everything lives on the server.
It only creates threads, starts runs and reads thread state, like a web app would.

Scenarios (all against graph "helpdesk"):
  S1 thread A, user kuba: "my order A-1042 arrived broken"      -> agent looks it up
  S2 thread A, same user: "what was my order number?"           -> remembers (server checkpointer)
  S3 thread B (new):      "what was my order number?"           -> does NOT know
  S4 thread C, user ola:  "check order A-1042"                   -> not her order, not found
  S5 thread A, user kuba: "please refund it"                     -> run stops on HITL interrupt
  S6 thread A:            resume with approve (YOUR TODO 3)      -> refund issued
Then automatic checks.

Run (server must be running, see lab12_agent.py):
  uv run python src/agent_lab/lab12/lab12_client.py
  uv run python src/agent_lab/lab12/lab12_client.py --url http://127.0.0.1:2025   # if dev picked another port
"""

import sys
from typing import Any

from langgraph_sdk import get_sync_client

URL = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else "http://127.0.0.1:2024"
GRAPH = "helpdesk"
client = get_sync_client(url=URL)


def last_text(state: dict[str, Any]) -> str:
    """Text of the last AI message in a run result (the values of the thread)."""
    for m in reversed(state.get("messages", [])):
        if m["type"] == "ai" and m["content"]:
            c = m["content"]
            return c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))
    return ""


def ask(thread_id: str, text: str, user_id: str) -> dict[str, Any]:
    """One run on a thread. runs.wait blocks until the run ends (or stops on an interrupt)."""
    result = client.runs.wait(
        thread_id,
        GRAPH,
        input={"messages": [{"role": "user", "content": text}]},
        context={"user_id": user_id},  # per-run, NOT remembered by the thread
    )
    reply = "(paused, waiting for a human)" if result.get("__interrupt__") else repr(last_text(result))
    print(f"\n[{user_id} @ thread ...{thread_id[-6:]}] {text}\n  -> {reply}")
    return result


def main() -> None:
    graphs = [a["graph_id"] for a in client.assistants.search()]
    print(f"Server {URL}, graphs: {graphs}")
    if GRAPH not in graphs:
        sys.exit(f"Graph '{GRAPH}' not found. Check the graph id in langgraph.json (TODO 1).")

    thread_a = client.threads.create()["thread_id"]
    thread_b = client.threads.create()["thread_id"]
    thread_c = client.threads.create()["thread_id"]

    ask(thread_a, "Hi, my order A-1042 arrived broken. Can you check it?", "kuba")
    s2 = ask(thread_a, "What was my order number again? Reply with just the number.", "kuba")
    s3 = ask(thread_b, "What was my order number again? Reply with just the number.", "kuba")
    s4 = ask(thread_c, "Can you check order A-1042 for me?", "ola")

    ask(thread_a, "Please refund it.", "kuba")
    thread = client.threads.get(thread_a)
    interrupts = [i for lst in (thread.get("interrupts") or {}).values() for i in lst]
    print(f"\nthread A status: {thread['status']}, interrupts: {len(interrupts)}")
    action = interrupts[0]["value"]["action_requests"][0] if interrupts else {}
    if action:
        print(f"  waiting for approval: {action['name']}({action['args']})")

    # TODO 3: the run is paused on the server, waiting for a human.
    #   Resume it with an "approve" decision. Same idea as Command(resume=...) in lab 5,
    #   but over HTTP: client.runs.wait(thread_id, GRAPH, command={"resume": ...}, context=...)
    #   The resume value has the same shape as in lab 5: {"decisions": [ ... ]}.
    #   Assign the run result to s6.

    answer = input("Do you approve action? (approve/reject): ")
    if answer in ("approve", "yes", "y"):
        decision = "approve"
    elif answer in ("reject", "no", "n"):
        decision = "reject"
    else:
        sys.exit(f"Unknown answer: {answer!r}")

    s6 = client.runs.wait(
            thread_id=thread_a,
            assistant_id=GRAPH,
            command={"resume": {"decisions": [{"type": decision}]}},
            context={"user_id": "kuba"}
        )

    tool_results = [m["content"] for m in s6.get("messages", []) if m["type"] == "tool"]
    print(f"\n[resume] -> {last_text(s6)!r}")

    history = client.threads.get_history(thread_a, limit=200)
    print(f"\nthread A: {len(history)} checkpoints on the server, status now: {client.threads.get(thread_a)['status']}")

    checks = {
        "S2 same thread remembers A-1042": "A-1042" in last_text(s2),
        "S3 new thread does not know it": "A-1042" not in last_text(s3),
        "S4 ola cannot see kuba's order": "not found" in " ".join(
            str(m["content"]) for m in s4["messages"] if m["type"] == "tool"),
        "S5 run paused on issue_refund": thread["status"] == "interrupted" and action.get("name") == "issue_refund",
        "S5 refund for A-1042, 89 USD": action.get("args", {}).get("order_id") == "A-1042"
        and float(action.get("args", {}).get("amount", 0)) == 89.0,
        "S6 resume ran the refund": any("issued" in str(t) for t in tool_results),
        "S6 thread idle again": client.threads.get(thread_a)["status"] == "idle",
    }
    print("\nChecks:")
    for name, ok in checks.items():
        print(f"  [{'x' if ok else ' '}] {name}")
    print(f"{sum(checks.values())}/{len(checks)} passed")


if __name__ == "__main__":
    main()
