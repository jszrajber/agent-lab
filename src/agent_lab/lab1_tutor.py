from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain.tools import tool

load_dotenv()

PROMPT = """
    You are a Python tutor. Answer question connected only with coding in Python.

    If asked about any other domain simply answer:
    'I do not have a knowledge about this topic. Ask me about Python concepts.'

    In case of a quiz request do not give solutions to questions until answered.
"""


@tool
def python_fact(topic: str) -> str:
    """
    Returns a short description about Python components, for example mutability or generators.
    Always use it before writing quiz questions.
    """
    facts = {
        "mutability": "Lists and dictionaries are mutable, string and tuples are not",
        "generators": "Generator can be iterated only once."
    }
    return facts.get(topic, "I do not have informations about this topic")


agent = create_deep_agent(
    model="anthropic:claude-haiku-5-5",
    tools=[python_fact],
    system_prompt=PROMPT
)

result = agent.invoke({"messages": [{"role": "user", "content": "Prepare a Python mutability quiz for me, 2 questions"}]})

for m in result["messages"]:
    m.pretty_print()
