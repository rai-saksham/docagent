import time

from langchain_core.tools import tool

from app.llm import get_llm


@tool
def calculator(expression: str) -> float:
    """Evaluate an arithmetic expression."""
    return 0


llm = get_llm().bind_tools([calculator])
valid = 0
for i in range(10):
    try:
        calls = llm.invoke(f"Use the calculator: {37 + i} * {91 + i}?").tool_calls
        valid += (
            bool(calls) and calls[0]["name"] == "calculator" and "expression" in calls[0]["args"]
        )
    except Exception as exc:
        print(exc)
    time.sleep(10)
print(f"{valid}/10 valid tool calls")
