"""python -m eval.run_eval : saves each task as it finishes, so a re-run resumes."""

import json
import statistics
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from app import config
from app.agent import build_graph, run_agent
from app.llm import get_llm
from app.service import load_samples
from app.store import Store
from app.tools import build_tools

HERE = Path(__file__).parent
RUNS = HERE / "runs.jsonl"  # delete this file to start a fresh run


def main():
    tasks = [json.loads(x) for x in (HERE / "tasks.jsonl").read_text("utf-8").splitlines() if x]
    done = {}
    if RUNS.exists():
        done = {r["id"]: r for r in map(json.loads, RUNS.read_text("utf-8").splitlines())}
    store = Store(tempfile.mkdtemp())
    load_samples(store)
    llm = get_llm()
    graph = build_graph(llm, build_tools(store, llm))
    for task in tasks:
        if task["id"] in done:
            continue
        try:
            state = run_agent(graph, task["task"])
        except Exception as exc:  # rate limit etc.: stop and resume later
            print(f"Stopped at task {task['id']}: {exc}")
            break
        used = [t["tool"] for t in state["trace"]]
        expected = set(task["expected_tools"])
        extra = [t for t in used if t not in expected]
        row = {
            "id": task["id"],
            "type": task["type"],
            "tools": used,
            "tools_ok": expected <= set(used) and len(extra) <= 1,
            "steps": state["steps"],
            "latency_ms": state["latency_ms"],
            "answer": state["answer"],
        }
        with RUNS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        done[task["id"]] = row
        print(task["id"], used)
        time.sleep(30)  # stay under per-minute token limits
    rows = sorted(done.values(), key=lambda r: r["id"])
    if not rows:
        return
    lines = [
        f"# Results ({time.strftime('%d %b %Y')}, {len(rows)}/{len(tasks)} tasks)",
        "",
        f"Provider: {config.LLM_PROVIDER} {config.LLM_MODEL or '(default)'} · "
        f"LangGraph {version('langgraph')} · step budget {config.MAX_AGENT_STEPS}",
        "",
        f"Median latency: {statistics.median(r['latency_ms'] for r in rows):.0f} ms",
        "",
        f"Tool-call accuracy: {sum(r['tools_ok'] for r in rows)}/{len(rows)}",
        f"Average steps: {sum(r['steps'] for r in rows) / len(rows):.1f}",
        "",
        "| id | type | tools | tools ok | ms | score (0-2) |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['id']} | {r['type']} | {', '.join(r['tools'])} | {r['tools_ok']} "
        f"| {r['latency_ms']} | |"
        for r in rows
    ]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", "utf-8")


if __name__ == "__main__":
    main()
