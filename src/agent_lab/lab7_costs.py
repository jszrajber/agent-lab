import json
import random

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_quickjs import CodeInterpreterMiddleware

load_dotenv()

MODEL = "anthropic:claude-haiku-5-5"

PRICES = {
    "sonnet": (3.0, 15.0),
    "haiku": (1.0, 5.0),
    "opus": (15.0, 75.0),
}
BUDGETS = {"search": 9.5, "legal": 25.0, "hr": 10.0, "finance": 30.0, "marketing": 11.5}


def _generate_logs(n_per_team: int = 80) -> list[dict]:
    rng = random.Random(7)
    profile = {  # what model do they use
        "search": {"haiku": 6, "sonnet": 3, "opus": 1},
        "legal": {"sonnet": 5, "opus": 3, "haiku": 2},
        "hr": {"haiku": 8, "sonnet": 2, "opus": 0},
        "finance": {"sonnet": 6, "haiku": 3, "opus": 1},
        "marketing": {"haiku": 4, "sonnet": 5, "opus": 1},
    }
    logs = []
    for team, weights in profile.items():
        models = list(weights)
        for i in range(n_per_team):
            model = rng.choices(models, weights=[weights[m] for m in models])[0]
            logs.append({
                "id": f"{team}-{i:03d}",
                "team": team,
                "model": model,
                "input_tokens": rng.randint(2_000, 60_000),
                "output_tokens": rng.randint(200, 8_000),
            })
    return logs


LOGS = _generate_logs()


@tool
def list_teams() -> list:
    """List all teams that use the AI gateway. Returns a list of team names."""
    return list(BUDGETS)


@tool
def get_usage(team: str) -> list:
    """Get raw gateway call logs for one team (this month). Returns a list of
    [id, team, model, input_tokens, output_tokens]. Can be long (~80 rows)."""
    return [e for e in LOGS if e["team"] == team]


@tool
def get_pricing() -> dict:
    """Returns all pricing as a dict, USD per 1M tokens, {model: [input_price, output_price]}"""
    return {k: list(v) for k, v in PRICES.items()}


@tool
def get_budget(team: str) -> float:
    """Get the monthly budget in USD for one team."""
    return BUDGETS[team]


SYSTEM = (
    "You are a FinOps analyst for an internal AI platform. "
    "You track how much each team spends on LLM calls. "
    "Cost of one call = input_tokens / 1e6 * input_price + output_tokens / 1e6 * output_price, "
    "using the prices for that call's model. A team's cost is the sum over all its calls. "
    "Always take numbers from the tools and compute them exactly, never estimate. "
    "Round money to 2 decimals."
)

TASK = (
    "For every team: compute this month's total LLM cost in USD, "
    "compare it with the team's budget, and list which teams are over budget. "
    "Return a short table: team, cost, budget, over budget (yes/no)."
)

agent_plain = create_deep_agent(
    model=MODEL,
    tools=[list_teams, get_usage, get_pricing, get_budget],
    system_prompt=SYSTEM
)
result = agent_plain.invoke({"messages": [{"role": "user", "content": TASK}]})
print("------PLAIN AGENT RESULT------")
print(result["messages"][-1].text)
ai = [m for m in result["messages"] if m.type == "ai"]
print("Tury:", len(ai), "| narzędzia:", [tc["name"] for m in ai for tc in m.tool_calls])
print("Tokeny wejścia:", sum(m.usage_metadata["input_tokens"] for m in ai))

agent_ptc = create_deep_agent(
    model=MODEL,
    middleware=[CodeInterpreterMiddleware(ptc=[list_teams, get_usage, get_pricing, get_budget])],
    system_prompt=SYSTEM
)
result = agent_ptc.invoke({"messages": [{"role": "user", "content": TASK}]})
print("-----AGENT WITH PTC RESULT-----")
print(result["messages"][-1].text)
ai = [m for m in result["messages"] if m.type == "ai"]
print("Turns:", len(ai), "| tools:", [tc["name"] for m in ai for tc in m.tool_calls])
print("Input tokens:", sum(m.usage_metadata["input_tokens"] for m in ai))


def ground_truth() -> dict[str, float]:
    costs: dict[str, float] = {}
    for row in LOGS:
        p_in, p_out = PRICES[row["model"]]
        cost = row["input_tokens"] / 1e6 * p_in + row["output_tokens"] / 1e6 * p_out
        costs[row["team"]] = costs.get(row["team"], 0.0) + cost
    return costs


for team, cost in sorted(ground_truth().items()):
    print(team, round(cost, 2), "/", BUDGETS[team])