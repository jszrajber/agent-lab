"""Lab 20, part 1: the SERVER. A notes reader that may only touch the folders the CLIENT shares.

GOAL AND WHY
    A server with file tools runs with YOUR user's permissions: technically it can open
    ~/.ssh or your .env. Roots are the client saying "these folders are the workspace":
    the client announces the `roots` capability at initialize(), and the server asks for the
    current list with a REQUEST (`roots/list`), like sampling yesterday: server -> client.
    IMPORTANT: the protocol does NOT enforce roots. The client only hands over a list of URIs.
    Whether a path outside them is refused is decided by THIS file's code. Checks C4-C6 test it.

WHAT YOU WRITE HERE: TODO 2 (allowed_dirs) and TODO 3 (read_note).
    TODO 1, 4 and 5 are in lab20_roots.py. Do them in number order and rerun after each one.
Run nothing here directly; lab20_roots.py starts this server over stdio.

DATA SHAPES
    await ctx.session.list_roots()   -> types.ListRootsResult
        result.roots                 -> list[types.Root]
        root.uri                     -> FileUrl (pydantic URL object, NOT a str, NOT a Path)
                                        e.g. FileUrl('file:///Users/kuba/agent-lab/lab20_sandbox/kurs%20notes')
        root.uri.path                -> str '/Users/kuba/agent-lab/lab20_sandbox/kurs%20notes'
                                        still URL-encoded: a space is '%20'
        root.name                    -> str | None, a label for humans, e.g. 'kurs notes'
    urllib.parse.unquote('a%20b')    -> 'a b'
    Path('/x/notes/../secret.txt').resolve() -> Path('/x/secret.txt')   ('..' and symlinks removed)
    Path('/x/notes/a.md').is_relative_to(Path('/x/notes'))          -> True
    Path('/x/notes_private/a.md').is_relative_to(Path('/x/notes'))  -> False
"""
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

from mcp import types
from mcp.server.fastmcp import Context, FastMCP
from pydantic import Field

print("notes-reader (lab 20): start", file=sys.stderr)  # stderr! stdout is the JSON-RPC channel

mcp = FastMCP("notes-reader")


@mcp.tool()
async def show_roots(ctx: Context = None) -> str:
    """Show the raw roots the client sent (given, works after TODO 1)."""
    result = await ctx.session.list_roots()
    return "\n".join(f"name={root.name!r} uri={root.uri!r}" for root in result.roots)


async def allowed_dirs(ctx: Context) -> list[Path]:
    """Ask the client for its roots and turn them into real folders on disk."""
    caps = types.ClientCapabilities(roots=types.RootsCapability())
    cap = ctx.session.check_client_capability(caps)

    if not cap:
        raise ValueError("'list_roots_callback' not possible, enable roots first")

    result = await ctx.session.list_roots()

    paths = []
    for r in result.roots:
        url_str = str(r.uri)
        parsed = urlparse(url_str)
        path = unquote(parsed.path)

        paths.append(Path(path).resolve())

    await ctx.info(f"Available paths: {paths}")
    return paths


@mcp.tool()
async def list_notes(ctx: Context = None) -> str:
    """List all Markdown notes (*.md) in the folders the client shared. (given)"""
    dirs = await allowed_dirs(ctx)
    notes = sorted(str(p) for d in dirs for p in d.rglob("*.md"))
    return "\n".join(notes)


@mcp.tool()
async def read_note(
    path: str = Field(description="Absolute path to a note, as returned by list_notes"),
    ctx: Context = None,
) -> str:
    """Read one note. Only files inside the client's roots are allowed."""
    dirs = await allowed_dirs(ctx)
    p = Path(path).resolve()

    for d in dirs:
        if p.is_relative_to(d):
            return p.read_text()
    
    raise ValueError(f"Access denied: {p} is outside the client's roots: {[str(d) for d in dirs]}")


if __name__ == "__main__":
    mcp.run()
