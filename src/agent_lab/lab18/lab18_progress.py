"""Lab 18, part 2: the CLIENT. Show the server's progress and logs live, then run checks.

GOAL AND WHY
    Notifications are useless if the client doesn't listen. On the client side you register
    two callbacks:
      - logging_callback  -> on the ClientSession, for the WHOLE session (every log the server sends)
      - progress_callback -> on ONE call_tool, for that call only
    This time there is no MultiServerMCPClient and no agent: you use the official SDK directly,
    exactly like the course's CLI app, so you see what the adapter hides. No LLM = no API cost.

WHAT YOU WRITE HERE: TODO 5-7. Then answer the questions in TODO 8 (no code).

DATA SHAPES (what the SDK passes to your callbacks)
    on_log(params)                      params.level -> "info" / "warning" / ...
                                        params.data  -> the message (str)
    on_progress(progress, total, msg)   progress -> float, e.g. 2.0
                                        total    -> float | None, e.g. 4.0
                                        msg      -> str | None, e.g. "asyncio done"
    Both callbacks must be `async def`.

Run:  uv run python src/agent_lab/lab18/lab18_progress.py
"""
import asyncio
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_FILE = Path(__file__).parent / "lab18_mcp_server.py"
TOOL = "build_cheatsheet"
TOPICS = ["generators", "asyncio", "decorators", "mutability"]  # "asyncio" is NOT in FACTS on purpose

T0 = time.perf_counter()
logs: list[tuple[float, str, str]] = []                  # (seconds since start, level, message)
progress: list[tuple[float, float, float | None, str | None]] = []  # (seconds, progress, total, message)


def now() -> float:
    return round(time.perf_counter() - T0, 2)


async def on_log(params) -> None:
    logs.append((now(), params.level, str(params.data)))
    print(f"[{now():5.2f}s] [log {params.level}] {params.data}")


async def on_progress(done: float, total: float | None, message: str | None) -> None:
    bar = "#" * int(done) + "-" * int((total or done) - done)
    print(f"[{now():5.2f}s] [progress] {done:.0f}/{total:.0f} {bar} {message}")
    progress.append((now(), done, total, message))


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_FILE)])

    # stdio_client starts the server process and yields two streams (read, write).
    async with stdio_client(params) as (read, write):
        async with ClientSession(
            read, write, logging_callback=on_log
        ) as session:
            await session.initialize()

            tools = (await session.list_tools()).tools
            schema = next(t.inputSchema for t in tools if t.name == TOOL)
            print(f"[{now():5.2f}s] [app] {TOOL} args the model would see: {list(schema['properties'])}")

            # TODO 7: call the tool with {"topics": TOPICS} and pass on_progress as its progress callback.
            #   Same idea as TODO 6: find the right keyword argument of session.call_tool.
            result = await session.call_tool(
                name=TOOL,
                arguments={"topics": TOPICS},
                progress_callback=on_progress
            )

            t_result = now()
            text = result.content[0].text
            print(f"[{t_result:5.2f}s] [result]\n{text}\n")

    run_checks(schema, text, t_result)


def run_checks(schema: dict, text: str, t_result: float) -> None:
    warnings = [m for _, level, m in logs if level == "warning"]
    checks = {
        "C1 Context is hidden from the tool schema": list(schema["properties"]) == ["topics"],
        "C2 one progress notification per topic": len(progress) == len(TOPICS),
        "C3 progress goes up and ends at total": (
            [p for _, p, _, _ in progress] == sorted(p for _, p, _, _ in progress)
            and bool(progress) and progress[-1][1] == progress[-1][2] == len(TOPICS)
        ),
        "C4 an info log at the start": any(level == "info" for _, level, _ in logs),
        "C5 a warning names the unknown topic": any("asyncio" in m for m in warnings),
        "C6 progress arrived LIVE, not all at the end": bool(progress) and t_result - progress[0][0] >= 1.0,
        "C7 result has only the 3 known topics": text.count("\n") == 2 and "asyncio" not in text,
    }
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    print(f"{sum(checks.values())}/{len(checks)}")


if __name__ == "__main__":
    asyncio.run(main())


# TODO 8 (questions, no code). Answer from what you saw in the output, plus one experiment.
#   a) Experiment: remove progress_callback from call_tool (keep everything else) and run again.
#      Which notifications still arrive and which disappear? Why? (hint: progressToken in the
#      request's _meta; the server can only report progress for a request that asked for it)
#   b) Logs and progress both arrive while the tool runs. Name two differences between them
#      (look at what each carries and at where you registered each callback).
#   c) Who decides that logs go to the terminal: the server or the client? What does the
#      user see in Claude Desktop or Claude Code, which have no on_log of yours?
