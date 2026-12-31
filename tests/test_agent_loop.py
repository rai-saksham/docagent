from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.agent import build_graph, run_agent


class StubLLM:
    def __init__(self, *replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def call(expression, name="calculator"):
    return AIMessage("", tool_calls=[{"name": name, "args": {"expression": expression}, "id": "c"}])


@tool
def calculator(expression: str) -> dict:
    """Evaluate."""
    if expression == "boom":
        raise RuntimeError("broken")
    return {"result": 2}


def run(*replies, **kwargs):
    return run_agent(build_graph(StubLLM(*replies), [calculator], **kwargs), "task")


def test_repeat_is_blocked():
    state = run(call("1+1"), call("1+1"), AIMessage("2"))
    assert "repeated call blocked" in state["trace"][1]["output"]


def test_tool_error_is_recoverable():
    state = run(call("boom"), call("1+1"), AIMessage("2"))
    assert [t["ok"] for t in state["trace"]] == [False, True]


def test_step_budget():
    state = run(call("1"), call("2"), AIMessage("partial"), max_steps=2)
    assert state["steps"] == 2
    assert "Step budget reached" in state["answer"]


def test_invented_citation_is_removed():
    state = run(AIMessage("Fact [fake.pdf, p.1] [site](https://fake.example)"))
    assert "fake.pdf" not in state["answer"]
    assert "https://" not in state["answer"]
    assert "Not verified" in state["answer"]
