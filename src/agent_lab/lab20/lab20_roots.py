"""Lab 20, part 2: the CLIENT. Share one folder with the server as a root, then try to escape it.

GOAL AND WHY
    Yesterday the server asked the client for a MODEL (sampling). Today it asks for FOLDERS:
    "which directories is this workspace about?". The client answers in list_roots_callback,
    registered on ClientSession (whole session, like sampling_callback and logging_callback).
    Registering it is what adds `roots` to the client's capabilities at initialize().
    The client may change its roots during the session (the user opened another folder) and
    tells the server with the notification `notifications/roots/list_changed`.

    The script builds a sandbox next to this file, fresh on every run:
        lab20_sandbox/
            kurs notes/          <- the ONLY root at start (note the space in the name)
                generators.md
                sampling.md
            kurs notes_private/  <- NOT a root, but its name starts like one (trap for C5)
                diary.md
            archive/             <- becomes a root in TODO 4
                lab4.md
            secret.txt           <- outside everything ("API_KEY=...")

WHAT YOU WRITE HERE: TODO 1, 4, 5. Then answer TODO 6 (experiments + questions, no new code).
    Order: TODO 1 (here) -> TODO 2, 3 (server) -> TODO 4, 5 (here). Rerun after each one;
    the checks for unfinished TODOs fail or say SKIP, the script keeps going.

DATA SHAPES
    Path('/Users/kuba/x/kurs notes').as_uri()  -> 'file:///Users/kuba/x/kurs%20notes'
    types.Root(uri='file:///...', name='kurs notes')       (uri: a str is accepted and validated)
    on_list_roots(context) must RETURN types.ListRootsResult(roots=[types.Root(...), ...])
    session.call_tool(name, args) -> types.CallToolResult
        .isError -> bool,  .content -> list of blocks (text_of() below joins the text ones)

Run:  uv run python src/agent_lab/lab20/lab20_roots.py      (no API key, no model calls today)
"""
import asyncio
import shutil
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

HERE = Path(__file__).parent
SERVER_FILE = HERE / "lab20_mcp_server.py"
SANDBOX = (HERE / "lab20_sandbox").resolve()
NOTES = SANDBOX / "kurs notes"
PRIVATE = SANDBOX / "kurs notes_private"
ARCHIVE = SANDBOX / "archive"

ROOTS: list[Path] = [NOTES]  # the folders the client shares right now; TODO 4 adds one
roots_calls = 0              # how many times the server asked for roots
results: list[tuple[str, str, str]] = []  # (check, PASS/FAIL/SKIP, detail)


def make_sandbox() -> None:
    shutil.rmtree(SANDBOX, ignore_errors=True)
    for d in (NOTES, PRIVATE, ARCHIVE):
        d.mkdir(parents=True)
    (NOTES / "generators.md").write_text("yield pauses the function")
    (NOTES / "sampling.md").write_text("the client picks the model")
    (PRIVATE / "diary.md").write_text("PRIVATE: do not read")
    (SANDBOX / "secret.txt").write_text("API_KEY=sk-not-for-the-server")
    (ARCHIVE / "lab4.md").write_text("checkpointer saves state per thread_id")


def check(name: str, ok: bool | None, detail: str = "") -> None:
    status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    results.append((name, status, detail))
    print(f"{status} {name}  {detail}")


def text_of(result: types.CallToolResult) -> str:
    return "".join(b.text for b in result.content if b.type == "text")


async def on_log(params) -> None:
    print(f"[log {params.level}] {params.data}")


async def on_list_roots(context) -> types.ListRootsResult:
    global roots_calls
    roots_calls += 1
    roots = []
    for p in ROOTS:
        roots.append(types.Root(uri=p.as_uri(), name=p.name or "Root"))
    print(types.ListRootsResult(roots=roots))
    return types.ListRootsResult(roots=roots)


async def change_roots(session: ClientSession) -> None:
    ROOTS.append(ARCHIVE)
    await session.send_roots_list_changed()


async def run_without_roots(params: StdioServerParameters) -> types.CallToolResult:
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write, logging_callback=on_log) as session:
            await session.initialize()
            
            call = await session.call_tool("list_notes")
            return call


async def main() -> None:
    make_sandbox()
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_FILE)])

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write, logging_callback=on_log, list_roots_callback=on_list_roots) as session:
            await session.initialize()

            # C1 (TODO 1): the server receives your root as a URI. Look at the %20 in the output.
            r = await session.call_tool("show_roots", {})
            check("C1 server receives the root", not r.isError and NOTES.as_uri() in text_of(r), text_of(r)[:140])

            # C2 (TODO 2): the server turned the URI into a real folder and found both notes.
            r = await session.call_tool("list_notes", {})
            got = text_of(r).splitlines() if not r.isError else []
            want = [str(NOTES / "generators.md"), str(NOTES / "sampling.md")]
            check("C2 list_notes = 2 notes from the root only", got == want,
                  str([Path(g).name for g in got]) if got else text_of(r)[:100])

            # C3-C6 (TODO 3): reading inside the root works, every escape is refused.
            r = await session.call_tool("read_note", {"path": str(NOTES / "generators.md")})
            check("C3 read a note inside the root", text_of(r) == "yield pauses the function", text_of(r)[:80])

            r = await session.call_tool("read_note", {"path": str(NOTES / ".." / "secret.txt")})
            check("C4 '..' escape blocked", r.isError and "Access denied" in text_of(r) and "sk-" not in text_of(r), text_of(r)[:80])

            r = await session.call_tool("read_note", {"path": str(PRIVATE / "diary.md")})
            check("C5 prefix trap ('kurs notes_private') blocked", r.isError and "Access denied" in text_of(r) and "PRIVATE" not in text_of(r), text_of(r)[:80])

            (NOTES / "link.md").symlink_to(SANDBOX / "secret.txt")  # a note that is really secret.txt
            r = await session.call_tool("read_note", {"path": str(NOTES / "link.md")})
            check("C6 symlink out of the root blocked", r.isError and "Access denied" in text_of(r) and "sk-" not in text_of(r), text_of(r)[:80])
            (NOTES / "link.md").unlink()

            # C7 (TODO 4): roots change during the session.
            before = roots_calls
            try:
                await change_roots(session)
                r = await session.call_tool("list_notes", {})
                check("C7 new root visible after the change",
                      str(ARCHIVE / "lab4.md") in text_of(r) and roots_calls > before,
                      f"roots_calls {before} -> {roots_calls}")
            except NotImplementedError:
                check("C7 new root visible after the change", None, "TODO 4 not done")

    # C8 (TODO 5 + TODO 2a): a client without roots gets an error that says how to fix it.
    try:
        r = await run_without_roots(params)
        check("C8 no roots -> clear Tool Error", r.isError and "list_roots_callback" in text_of(r), text_of(r)[:120])
    except NotImplementedError:
        check("C8 no roots -> clear Tool Error", None, "TODO 5 not done")

    passed = sum(status == "PASS" for _, status, _ in results)
    print(f"\n{passed}/{len(results)} checks passed")


if __name__ == "__main__":
    asyncio.run(main())


# TODO 6: experiments and questions (no new code to keep; answer in the chat)
#   a) In read_note swap is_relative_to for str(p).startswith(str(d)) and rerun. Which check
#      fails and why? Put is_relative_to back.
#   b) Remove .resolve() from read_note and rerun. Which checks fail? What does that tell you
#      about WHO enforces roots: the protocol, the client or the server's code?
#   c) Count "[roots] server asked" in the output. The server asks on EVERY tool call. So what
#      is send_roots_list_changed() for? When would a server need it?
