"""Lab 21, part 2: the CLIENT. One set of tools, three ways to reach it.

GOAL AND WHY
    In labs 15-20 the client always started the server itself (stdio). A shared company
    server works differently: it is already running and you only know its URL. Here you
    connect both ways, see what is shared and what is not, and finally send a tool call
    by hand, without the MCP SDK, to see that it is just JSON in an HTTP POST.

WHAT YOU WRITE HERE: TODO 2, 3, 4. TODO 1 is in lab21_mcp_server.py, do it first.
    Rerun after each one. Unfinished TODOs show SKIP or FAIL, the script keeps going.
    TODO 5 is questions only.

DATA SHAPES
    stdio_client(params)          gives 2 things: (read, write)
    streamable_http_client(url)   gives 3 things: (read, write, get_session_id)
        get_session_id            a FUNCTION; get_session_id() -> str | None (after initialize)
    session.call_tool(...)        -> types.CallToolResult (an object: result.content[0].text)
    httpx response.json()         -> dict (keys: data["result"]["content"][0]["text"])

VERSION
    This lab uses the 1.x SDK, like the course: uv add "mcp>=1.28,<2"

Run:  uv run python src/agent_lab/lab21/lab21_transports.py      (no API key, no model calls)
"""
import asyncio
import socket
import subprocess
import sys
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

SERVER_FILE = Path(__file__).parent / "lab21_mcp_server.py"
HTTP_URL = "http://127.0.0.1:8021/mcp"
STATELESS_URL = "http://127.0.0.1:8022/mcp"
results: list[str] = []


def text_of(result: types.CallToolResult) -> str:
    return "".join(b.text for b in result.content if b.type == "text")


async def count_over_stdio() -> str:
    """Given: connect over stdio, call `count` once, disconnect. The pattern from labs 18-20."""
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_FILE), "stdio"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return text_of(await session.call_tool("count", {}))


async def count_over_http(url: str) -> tuple[str, str | None]:
    """Connect to a RUNNING server, call `count` once, return (text, session id)."""
    async with streamable_http_client(url) as (read, write, get_session_id):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool("count")
            return (result.content[0].text, get_session_id())


async def two_clients() -> dict[str, list[str]]:
    """Two clients one after another, over each transport. What does each one get?"""
    s1 = await count_over_stdio()
    s2 = await count_over_stdio()

    h1 = await count_over_http(HTTP_URL)
    h2 = await count_over_http(HTTP_URL)

    return {"stdio": [s1, s2], "http": [h1[0], h2[0]]}


async def count_by_hand() -> str:
    """Call `count` on the stateless server with plain httpx: no ClientSession, no initialize."""
    headers = {"Accept": "application/json, text/event-stream"}

    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "count",
            "arguments": {}
            }
    }

    async with httpx.AsyncClient() as http:
        response = await http.post(STATELESS_URL, json=message, headers=headers)

    data = response.json()
    content = data.get("result", {}).get("content")

    result = ""
    if content:
        result = content[0].get("text")

    return result


# ---------- given: checks and starting the HTTP servers ----------

def root_cause(e: BaseException) -> BaseException:
    while isinstance(e, BaseExceptionGroup):  # async with wraps errors in groups
        e = e.exceptions[0]
    return e


async def check(name: str, coro, is_ok) -> None:
    try:
        value = await asyncio.wait_for(coro, timeout=15)
        status, detail = ("PASS" if is_ok(value) else "FAIL"), str(value)[:160]
    except Exception as e:
        cause = root_cause(e)
        status = "SKIP" if isinstance(cause, NotImplementedError) else "FAIL"
        detail = f"{type(cause).__name__}: {cause}"[:160]
    results.append(status)
    print(f"{status} {name}  {detail}")


def port_open(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


async def start_server(mode: str, port: int) -> subprocess.Popen:
    """Start an HTTP server as a separate process and wait until its port answers."""
    if port_open(port):
        sys.exit(f"Port {port} is taken, probably by an old server. Find it with: lsof -i :{port}")
    process = subprocess.Popen([sys.executable, str(SERVER_FILE), mode, str(port)])
    while process.poll() is None and not port_open(port):
        await asyncio.sleep(0.1)
    return process


async def main() -> None:
    servers = [await start_server("http", 8021), await start_server("stateless", 8022)]
    try:
        await check("C1 stdio works", count_over_stdio(), lambda v: v == "1")
        await check("C2 HTTP works and gives a session id", count_over_http(HTTP_URL),
                    lambda v: v[0] == "1" and bool(v[1]))
        await check("C3 stdio = private process, HTTP = shared", two_clients(),
                    lambda v: v == {"stdio": ["1", "1"], "http": ["2", "3"]})
        await check("C4 stateless server gives no session id", count_over_http(STATELESS_URL),
                    lambda v: v == ("1", None))
        await check("C5 tool call by hand, without initialize", count_by_hand(), lambda v: v == "2")
    finally:
        for process in servers:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
    print(f"\n{results.count('PASS')}/{len(results)} checks passed")


if __name__ == "__main__":
    asyncio.run(main())


# TODO 5: questions (answer in the chat)
#   a) In C3 stdio gave 1, 1 and HTTP gave 2, 3. Why? Where does `calls` live?
#   b) The company runs 3 copies of the server behind a load balancer. Which mode is easier
#      to run that way, "http" or "stateless", and why?
#   c) C5: which things did you do by hand that ClientSession normally does for you?
