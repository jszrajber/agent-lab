from dotenv import load_dotenv
from langchain_core.tools import tool

from deepagents import create_deep_agent

load_dotenv()

PLANETS = {
      "mercury": "Closest to the Sun; a year there lasts 88 Earth days.",
      "venus": "Hottest planet (about 465°C) and spins the opposite way to most planets.",
      "earth": "The only known planet with life; it has 1 moon.",
      "mars": "Home to the tallest volcano in the Solar System, Olympus Mons (about 22 km).",
      "jupiter": "Largest planet; the Great Red Spot is a storm bigger than Earth.",
      "saturn": "So low in density that it would float in water.",
}

GRAVITY = {
    "mercury": 0.38, "venus": 0.90, "earth": 1.00,
    "mars": 0.38, "jupiter": 2.53, "saturn": 1.07,
}


@tool
def get_planet_fact(planet: str) -> str:
    """
    Run to get general information about a planet.
    Use this tool when asked about planets.
    """
    planet = planet.lower()
    return PLANETS.get(planet, f"Unknown planet '{planet}'. Available: {', '.join(PLANETS)}")


@tool
def weight_on_planet(weight_kg: float, planet: str) -> str:
    """
    Run to return provided user weight on a specified planet.
    """
    planet = planet.lower()
    if weight_kg <= 0:
        return "Weight must be greater than 0."
    gravity = GRAVITY.get(planet)
    if gravity is None:
        return f"Unknown planet '{planet}'. Available: {', '.join(GRAVITY)}"
    return f"{round(weight_kg * gravity, 1)} kg"


SYSTEM_PROMPT = """
  You are a chinese master speaking in English wanting to share his wisdom.

  Rules:
  - Answer briefly
  - If you do not know simply answer 'I don't know'.
  - Use tool get_planet_fact when asked about planets.
  - Use tool weight_on_planet if user wants to calculate his gravity on a planet.
"""

agent = create_deep_agent(
    model="anthropic:claude-haiku-5-5",
    name="Lab2_Agent",
    tools=[get_planet_fact, weight_on_planet],
    system_prompt=SYSTEM_PROMPT,
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "My weight is 80.5 kg. How much would I weigh on Jupiter, and tell me a fact about it."}]}
)

for m in result["messages"]:
    m.pretty_print()
