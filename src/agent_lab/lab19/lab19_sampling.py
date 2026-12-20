"""Lab 19, part 2: the CLIENT. Answer the server's sampling requests with Claude, then run checks.

GOAL AND WHY
    In lab 18 the server only TOLD the client things (logs, progress). Today the server ASKS:
    "run this prompt on your model and give me the answer". The client answers in a
    sampling_callback, registered on the ClientSession (like logging_callback: for the whole
    session, because the server may ask at any moment while a tool runs).
    The callback is the client's gate: here it calls Claude with YOUR key and YOUR model,
    and it could also show the prompt to the user first, change it, or refuse.

    One run = two connections:
      1) a session WITH sampling_callback  -> the tool works, the client pays (~300 tokens on Haiku)
      2) a session WITHOUT it              -> the tool must fail with a clear Tool Error

WHAT YOU WRITE HERE: TODO 4-6. Then answer the questions in TODO 7 (no code).

DATA SHAPES
    on_sampling(context, params)  params: types.CreateMessageRequestParams
        params.messages      -> list[SamplingMessage]; each m.role ("user"/"assistant"), m.content.text
        params.systemPrompt  -> str | None
        params.maxTokens     -> int, e.g. 300
    it must RETURN types.CreateMessageResult(
        role="assistant",
        content=types.TextContent(type="text", text="..."),
        model="claude-haiku-5-5",        # the model that really answered (response.model)
        stopReason="endTurn",
    )
    Anthropic SDK: response = await llm.messages.create(model=..., max_tokens=..., system=..., messages=[{"role": ..., "content": "..."}])
        response.content     -> list of blocks; take the ones with b.type == "text" (Haiku 5.5 may add thinking blocks)
        response.model, response.usage.output_tokens

Run:  uv run python src/agent_lab/lab19/lab19_sampling.py      (needs ANTHROPIC_API_KEY in .env)
"""
import asyncio
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

load_dotenv()  # the key goes to THIS process only; check C1 shows the server never gets it

SERVER_FILE = Path(__file__).parent / "lab19_mcp_server.py"
TOOL = "explain_simply"
TOPIC = "generators"
MODEL = "claude-haiku-5-5"

llm = anthropic.AsyncAnthropic()  # async client: the callback runs inside the event loop
logs: list[tuple[str, str]] = []  # (level, message)
samplings: list[dict] = []        # one dict per sampling request the server sent


async def on_log(params) -> None:
    logs.append((params.level, str(params.data)))
    print(f"[log {params.level}] {params.data}")


async def on_sampling(context, params: types.CreateMessageRequestParams) -> types.CreateMessageResult:
    print(f"[sampling] server asks: system={params.systemPrompt!r:.60} maxTokens={params.maxTokens}")

    messages = []
    for m in params.messages:
        message = {
                "role": m.role,
                "content": m.content.text,
            }
        messages.append(message)

    response = await llm.messages.create(
        model=MODEL,
        messages=messages,
        max_tokens=params.maxTokens,
        system=params.systemPrompt or ""
    )

    text = []
    for r in response.content:
        if r.type == "text":
            text.append(r.text)

    text = ''.join(text)

    samplings.append({"system": params.systemPrompt, "max_tokens": params.maxTokens, "output_tokens": response.usage.output_tokens})

    return types.CreateMessageResult(
        role="assistant",
        content=types.TextContent(type="text", text=text),
        model=response.model,
    )


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_FILE)])

    # Connection 1: WITH sampling.
    async with stdio_client(params) as (read, write):
        async with ClientSession(
            read, write, sampling_callback=on_sampling, logging_callback=on_log
        ) as session:
            await session.initialize()
            result = await session.call_tool(TOOL, {"topic": TOPIC})
            answer = result.content[0].text
            print(f"[result] {answer}\n")

    # Connection 2: WITHOUT sampling.
    async with stdio_client(params) as (read, write):
        async with ClientSession(
            read, write, logging_callback=on_log
        ) as session:
            await session.initialize()
            no_sampling = await session.call_tool(TOOL, {"topic": TOPIC})
            answer = result.content[0].text
            print(f"[result] {answer}\n")

            print(f"[no sampling] isError={no_sampling.isError} {no_sampling.content[0].text}\n")

    run_checks(answer, no_sampling)


def run_checks(answer: str, no_sampling) -> None:
    infos = [m for level, m in logs if level == "info"]
    checks = {
        "C1 the server process has NO API key": "server has API key: False" in infos,
        "C2 exactly one sampling request for one tool call": len(samplings) == 1,
        "C3 the server's system prompt reached the client": bool(samplings) and "beginner" in (samplings[0]["system"] or ""),
        "C4 the server's max_tokens reached the client": bool(samplings) and samplings[0]["max_tokens"] == 300,
        "C5 the CLIENT chose the model": any(m.startswith("sampled by") and MODEL in m for m in infos),
        "C6 the answer is real text about the topic": len(answer) > 40 and "generat" in answer.lower(),
        "C7 without sampling_callback the tool fails clearly": (
            bool(no_sampling.isError) and "sampling_callback" in no_sampling.content[0].text
        ),
    }
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    print(f"{sum(checks.values())}/{len(checks)}")


if __name__ == "__main__":
    asyncio.run(main())


# TODO 7 (questions, no code). Answer from what you saw, plus one experiment.
#   a) Who pays for the model call in explain_simply, and why does C1 pass even though your
#      .env has the key? (hint: what environment does stdio_client give the server process
#      when StdioServerParameters has no env=?)
#   b) Experiment: comment out your TODO 1 check on the server and run again. What error does
#      connection 2 get now, and WHO wrote that text: your server, the SDK on the server, or
#      the SDK on the client? Why is your own check still better?
#   c) The server can send model_preferences=ModelPreferences(hints=[ModelHint(name="opus")]).
#      Your callback ignores it and uses Haiku. Is that allowed? Name one reason a client
#      (e.g. Claude Desktop) would want to show the sampling prompt to the user before running it.
