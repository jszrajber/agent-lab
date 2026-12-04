import sys

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()


# Missing thread ID
def missing_id_attempt():
    agent = create_deep_agent(
        model="anthropic:claude-haiku-5-5",
        checkpointer=InMemorySaver()
        )
    try:
        response = agent.invoke({"messages": [{"role": "user", "content": "What is my favourite color?"}]})
        print(response["messages"][-1].content)
    except Exception as e:
        print(f"{type(e).__name__}: {e}")


def chat(thread_id: str) -> None:
    with SqliteSaver.from_conn_string("lab4.db") as saver:
        agent = create_deep_agent(
            model="anthropic:claude-haiku-5-5",
            checkpointer=saver
        )

        config = {"configurable": {"thread_id": f"tutor:{thread_id}"}}
        while True:
            try:
                text = input("ty> ")
            except (KeyboardInterrupt, EOFError):
                break

            if text == "/quit":
                break

            if text == "/history":
                history = list(agent.get_state_history(config))
                for i, snap in enumerate(history):
                    msgs = snap.values.get("messages", [])
                    last = msgs[-1] if msgs else None
                    if last is None:
                        print(i, 0, "-", "(pusty start)")
                        continue  
                    print(i, len(msgs), last.type, last.text[:40])
                continue

            # Note to self: checkpoint_id points to a specific snapshot within the same thread_id.
            # Without it, invoke resumes from the latest snapshot; with it, from that moment (creates a branch).
            if text.startswith("/fork "):
                _, n, msg = text.split(" ", 2)
                history = list(agent.get_state_history(config))
                old_config = history[int(n)].config
                response = agent.invoke(
                    {"messages": [{"role": "user", "content": msg}]},
                    config=old_config
                    )
                print(response["messages"][-1].text)
                continue

            response = agent.invoke(
                {"messages": [{"role": "user", "content": text}]},
                config=config
                )

            print(response["messages"][-1].text)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "default"
    if arg == "--demo":
        missing_id_attempt()
    else:
        chat(arg)
