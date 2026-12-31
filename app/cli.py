"""python -m app.cli "your task" """

import sys
import tempfile

from app.agent import build_graph, run_agent
from app.llm import get_llm
from app.service import load_samples
from app.store import Store
from app.tools import build_tools


def main():
    store = Store(tempfile.mkdtemp())
    load_samples(store)
    llm = get_llm()
    state = run_agent(build_graph(llm, build_tools(store, llm)), " ".join(sys.argv[1:]))
    for i, step in enumerate(state["trace"], 1):
        print(f"Step {i}: {step['tool']} {step['args']} ({step['ms']} ms)\n  {step['output']}")
    print("\n" + state["answer"])


if __name__ == "__main__":
    main()
