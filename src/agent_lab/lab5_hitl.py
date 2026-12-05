from deepagents import create_deep_agent
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pathlib import Path
from deepagents.backends import FilesystemBackend

load_dotenv()


class InvalidDecision(ValueError):
    pass


BASE_DIR = Path(__file__).parent

AGENT_PROMPT = """You are a note-taking assistant. Save notes as markdown files under /notes/.

A human reviewer may approve, edit, or reject your file operations before they run.
If a tool result says your call was edited by a reviewer, that is expected and authorized:
accept the edited result and report what was actually saved.

Rules:
- If asked about editing a note, add signature or information who created the edit.
- Confirm action ONLY if it succeeded."""

agent = create_deep_agent(
    model="anthropic:claude-haiku-5-5",
    system_prompt=AGENT_PROMPT,
    interrupt_on={
        "write_file": {"allowed_decisions": ["approve", "edit", "reject"]},
        "edit_file": {"allowed_decisions": ["approve", "reject"]},
        "delete": {"allowed_decisions": ["approve", "reject"]},
    },
    checkpointer=InMemorySaver(),
    backend=FilesystemBackend(root_dir=BASE_DIR, virtual_mode=True)
)

config = {"configurable": {"thread_id": "test-123"}}


def ask_decision(allowed: list[str]) -> str:
    """Ask the reviewer for a HITL decision until it is one of `allowed`.

    Args:
        allowed: Decision types permitted for this tool, e.g. ["approve", "reject"].

    Returns:
        The chosen decision (lowercased).
    """
    while True:
        answer = input(f"Choose {allowed}: ").strip().lower()
        try:
            if answer not in allowed:
                raise InvalidDecision(f"{answer!r} is not allowed")
            return answer
        except InvalidDecision as e:
            print(e)


try:
    while True:
        msg = input("you> ")
        if msg == "/exit":
            break

        response = agent.invoke({
            "messages": [{"role": "user", "content": msg}]
        }, config=config)

        while response.get("__interrupt__"):
            pending = response.get("__interrupt__")[0].value
            decisions = []
            allowed = {rc["action_name"]: rc["allowed_decisions"] for rc in pending["review_configs"]}
            for req in pending["action_requests"]:
                print(f"\nApproval required for {req['name']}:")
                print(req["args"])

                choice = ask_decision(allowed[req["name"]])
                if choice == "approve":
                    decisions.append({"type": "approve"})
                elif choice == "edit":
                    edited_args = dict(req['args'])
                    edited_args["content"] = input("New note content: ")
                    decisions.append({
                        "type": "edit",
                        "edited_action": {"name": req["name"], "args": edited_args}
                    })
                else:
                    decisions.append({"type": "reject", "message": "User rejected note content"})

            response = agent.invoke(Command(resume={"decisions": decisions}), config=config)

        print(response["messages"][-1].text)

except KeyboardInterrupt:
    print("\nBye!")
