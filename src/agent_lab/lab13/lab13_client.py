"""Lab 13, part 2: the CLIENT. A sales rep talks to the "sales" graph over HTTP.

Scenarios (one thread, the rep is the same person all the time):
  S1 "prepare a brief on Northwind"        -> supervisor STARTS the researcher and answers at once
  S2 "meanwhile, max discount for 3 years?" -> answered while the researcher is still busy
  N  (no message from us)                   -> researcher finishes, server wakes the supervisor
  S3 "champion's name, contract end?"       -> supervisor uses the finished brief
Then automatic checks.

Run (server must be running, see lab13_agent.py):
  uv run python src/agent_lab/lab13/lab13_client.py
"""

import re
import sys
import time
from typing import Any

from langgraph_sdk import get_sync_client

URL = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else "http://127.0.0.1:2024"
GRAPH = "sales"
SLOW = 8.0  # keep in sync with lab13_agent.SLOW
client = get_sync_client(url=URL)


def text_of(m: dict[str, Any]) -> str:
    c = m["content"]
    return c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))


def last_text(values: dict[str, Any]) -> str:
    for m in reversed(values.get("messages", [])):
        if m["type"] == "ai" and m["content"]:
            return text_of(m)
    return ""


def ask(thread_id: str, text: str) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    values = client.runs.wait(thread_id, GRAPH, input={"messages": [{"role": "user", "content": text}]})
    took = time.perf_counter() - t0
    print(f"\n[rep, {took:.1f}s] {text}\n  -> {last_text(values)!r}")
    return values, took


def main() -> None:
    graphs = {a["graph_id"] for a in client.assistants.search()}
    print(f"Server {URL}, graphs: {sorted(graphs)}")
    if not {"sales", "researcher"} <= graphs:
        sys.exit("Need graphs 'sales' and 'researcher' in langgraph.json (TODO 1).")

    thread = client.threads.create()["thread_id"]

    s1, _ = ask(thread, "Prepare an account brief on Northwind Robotics before my call tomorrow.")
    tasks = list((s1.get("async_tasks") or {}).values())
    task = tasks[0] if tasks else {}
    sub_thread = task.get("thread_id")
    status_after_s1 = client.threads.get(sub_thread)["status"] if sub_thread else "no task"
    print(f"  background task: {task.get('agent_name')} on thread ...{str(sub_thread)[-6:]}, "
          f"researcher thread status: {status_after_s1}")

    s2, _ = ask(thread, "Meanwhile: what is the max discount I can give for a 3-year contract?")
    status_after_s2 = client.threads.get(sub_thread)["status"] if sub_thread else "no task"
    print(f"  researcher thread status: {status_after_s2}")

    # N: we send NOTHING. When the researcher ends, the server starts a run on OUR thread.
    print("\nWaiting for the researcher to wake the supervisor ", end="", flush=True)
    runs_before = len(client.runs.list(thread))
    woke = False
    for _ in range(60):
        time.sleep(2)
        print(".", end="", flush=True)
        if len(client.runs.list(thread)) > runs_before and client.threads.get(thread)["status"] == "idle":
            woke = True
            break
    print()
    note = client.threads.get_state(thread)["values"]
    print(f"[notification run] -> {last_text(note)!r}" if woke else "No notification run in 120 s.")

    s3, _ = ask(thread, "What is the champion's name and when does their contract end?")

    sub_msgs = client.threads.get_state(sub_thread)["values"].get("messages", []) if sub_thread else []
    took = next((float(x) for m in sub_msgs if m["type"] == "tool"
                 for x in re.findall(r"research_company took ([\d.]+)s", text_of(m))), None)
    print(f"\nresearch_company took: {took}s (SLOW = {SLOW}s per lookup)")
    final_task = (client.threads.get_state(thread)["values"].get("async_tasks") or {}).get(task.get("task_id"), {})

    checks = {
        "S1 started account_researcher in the background": task.get("agent_name") == "account_researcher",
        "S1 supervisor answered before the researcher finished": status_after_s1 == "busy",
        "S2 discount answered (15%) while researcher still busy": "15" in last_text(s2) and status_after_s2 == "busy",
        "N  server woke the supervisor without a client message": woke,
        "S3 brief facts reached the rep (Marta, 31.03)": "Marta" in last_text(s3) and "31" in last_text(s3),
        "S3 task marked success in supervisor state": final_task.get("status") == "success",
        "R1 lookups ran concurrently (TODO 3, asyncio.gather)": took is not None and took < 1.5 * SLOW,
    }
    print("\nChecks:")
    for name, ok in checks.items():
        print(f"  [{'x' if ok else ' '}] {name}")
    print(f"{sum(checks.values())}/{len(checks)} passed")


if __name__ == "__main__":
    main()
