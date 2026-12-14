"""Lab 13, part 1: a sales assistant with an ASYNC subagent (two graphs on one server).

Yesterday one graph ("helpdesk") ran in `langgraph dev`. Today the same server runs TWO:
  - "sales"       the supervisor the sales rep talks to (fast questions: discount policy)
  - "researcher"  a slow background worker that writes an account brief before a call
The supervisor does NOT call the researcher like a function (sync `task` from lab 11).
It starts a background run with `start_async_task`, gets a task_id at once and keeps
talking to the rep. When the brief is done, the server wakes the supervisor (notify_parent).

Setup:
  TODO 1: add "sales" and "researcher" to langgraph.json (keep "helpdesk")
  uv run langgraph dev --n-jobs-per-worker 1              # terminal 1 (yes, 1 on purpose)
  uv run python src/agent_lab/lab13/lab13_client.py       # terminal 2

Your job: TODO 1-4 (TODO 3 is the Python part: asyncio.gather).
TODO 4 (no code): with 1 worker slot, look at how long S2 takes and what status the
  researcher has after it. Then restart with `--n-jobs-per-worker 4` and run again.
  Explain in one sentence what changed. (Each active run takes one slot.)
Cost: Haiku 5.5, ~2-3 cents per client run.
"""

import asyncio
import time

from deepagents import AsyncSubAgent, create_deep_agent
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()
MODEL = "anthropic:claude-haiku-5-5"
SLOW = 8.0  # seconds each fake lookup takes; a real one would be an HTTP call to a CRM / news API

# TODO 1: langgraph.json (repo root). Add two graph ids next to "helpdesk":
#   "sales"      -> this file, variable `sales`
#   "researcher" -> this file, variable `researcher`
#   graph_id in the AsyncSubAgent spec below must match the id you write there.

# ---------------------------------------------------------------- fake data sources
CRM = {
    "northwind": "Northwind Robotics: 120 seats on the Team plan since 2024, contract ends 31.03, "
                 "champion: Marta Nowak (Head of Ops), open ticket about SSO.",
}
NEWS = {
    "northwind": "Northwind Robotics announced a hiring freeze until Q2 and a new plant in Wroclaw.",
}


async def fetch_crm(company: str) -> str:
    """Slow CRM lookup. `await asyncio.sleep` = waiting for the network WITHOUT blocking the server."""
    await asyncio.sleep(SLOW)
    return CRM.get(company.lower().split()[0], f"No CRM record for {company}.")


async def fetch_news(company: str) -> str:
    """Slow news lookup."""
    await asyncio.sleep(SLOW)
    return NEWS.get(company.lower().split()[0], f"No news for {company}.")


@tool
async def research_company(company: str) -> str:
    """Collect the CRM record and recent news about a company. Slow (several seconds)."""
    start = time.perf_counter()

    # TODO 3 (Python: asyncio). These two lookups are independent, yet the code below
    #   waits for the first one before it even starts the second: 2 x SLOW seconds.
    #   Run them CONCURRENTLY with asyncio.gather(...) so it takes ~1 x SLOW.
    #   Then run the client again and watch the "research_company took" line and check R1.
    crm, news = await asyncio.gather(fetch_crm(company), fetch_news(company))

    took = time.perf_counter() - start
    return f"CRM: {crm}\nNEWS: {news}\n(research_company took {took:.1f}s)"


# ---------------------------------------------------------------- graph 2: researcher
researcher = create_deep_agent(
    model=MODEL,
    system_prompt=(
        "You prepare account briefs for sales calls. Call research_company exactly once, "
        "then answer with a brief of max 5 bullet points. Keep every concrete fact "
        "(names, dates, numbers, places). Do not use file tools."
    ),
    tools=[research_company],
)

# ---------------------------------------------------------------- graph 1: sales supervisor
@tool
def discount_policy(contract_years: int) -> str:
    """Maximum discount a sales rep may give for a contract of this length (in years)."""
    return {1: "max 5%", 2: "max 10%", 3: "max 15%"}.get(contract_years, "max 15%, longer deals need VP approval")


# TODO 2: describe the background researcher as an AsyncSubAgent
#   - name: "account_researcher" (the client checks this name)
#   - description: what it does AND that it is slow / runs in the background,
#     the supervisor picks a subagent by this text (same as tools and sync subagents)
#   - graph_id: the id of the researcher graph in langgraph.json
#   - no url: same server, in-process (ASGI) transport
#   Question to think about: why can't you pass the `researcher` variable itself here,
#   like you passed a dict with a system_prompt to sync subagents in lab 11?
ACCOUNT_RESEARCHER: AsyncSubAgent = AsyncSubAgent(
    name="account_researcher",
    description=(
        "Researches a company (CRM record + recent news) and writes a short account brief "
        "before a sales call. Use when the rep asks for a brief or research on a company. "
        "Slow (10-20 s), runs in the background, so don't wait for it."
    ),
    graph_id="researcher",
)

sales = create_deep_agent(
    model=MODEL,
    system_prompt=(
        "You are a sales assistant. For an account brief, start the account_researcher in "
        "the background with start_async_task, tell the rep it is running and keep helping "
        "with other questions. Do not wait for it and do not check it unless the rep asks. "
        "When a finished brief arrives, pass on its key facts. Answer in max 4 sentences."
    ),
    tools=[discount_policy],
    subagents=[ACCOUNT_RESEARCHER],
)
