"""Lab 21, part 1: the SERVER. The same tools over two transports.

GOAL AND WHY
    A transport is only HOW messages travel. The messages (tools/list, tools/call) and the
    tools stay the same. What changes is who starts the server and who shares it:
        stdio            the client starts its own private server process, messages go
                         through stdin/stdout, one client per process
        streamable-http  the server runs on its own and waits on a port, messages are
                         HTTP POSTs, many clients talk to one process

WHAT YOU WRITE HERE: TODO 1 (the last lines). TODO 2, 3 and 4 are in lab21_transports.py.

MODES (lab21_transports.py starts this file for you)
    lab21_mcp_server.py stdio            private process
    lab21_mcp_server.py http 8021        HTTP with sessions: the server remembers each client
    lab21_mcp_server.py stateless 8022   HTTP without sessions: every request stands alone
"""
import os
import sys

from mcp.server.fastmcp import FastMCP

mode = sys.argv[1] if len(sys.argv) > 1 else "stdio"         # "stdio" | "http" | "stateless"
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8021

print(f"counter (lab 21): start, mode={mode}, pid={os.getpid()}", file=sys.stderr)

mcp = FastMCP(
    "counter",
    port=port,                          # ignored by stdio
    stateless_http=mode == "stateless",  # no Mcp-Session-Id, nothing remembered per client
    json_response=mode == "stateless",   # answer with plain JSON instead of an SSE stream
    log_level="CRITICAL",
)

calls = 0  # lives in the memory of THIS process


@mcp.tool()
def count() -> str:
    """Add one to the counter and return its value."""
    global calls
    calls += 1
    return str(calls)


if __name__ == "__main__":
    transport = "stdio" if mode == "stdio" else "streamable-http"
    mcp.run(transport=transport)
