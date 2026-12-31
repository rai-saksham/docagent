"""Chat UI with a step trace. Calls the agent in-process."""

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="DocAgent", page_icon="🧭")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except Exception:
    pass  # no secrets file locally

from app.agent import build_graph, run_agent  # noqa: E402
from app.llm import get_llm  # noqa: E402
from app.service import add_pdf, load_samples  # noqa: E402
from app.store import Store  # noqa: E402
from app.tools import build_tools  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"
EXAMPLES = [
    "Compare the best test accuracy in the VGG16 and Enhanced CNN studies and give the gap.",
    "What accuracy did XGBoost reach on NSCLC, and how far is that from VGG16's accuracy?",
    "Write a short report on the data and method of the Gilgit-Baltistan land-cover study.",
]


@st.cache_resource(show_spinner="Indexing sample documents...")
def sample_store():
    store = Store(tempfile.mkdtemp())
    load_samples(store)
    return store


def show_result(step):
    result = step.get("result")
    if result is None:
        st.text(step["output"])
        return
    st.caption(" · ".join(f"{k}: {v}" for k, v in step["args"].items() if k != "sections"))
    if "error" in result:
        st.warning(result["error"])
    elif step["tool"] == "calculator":
        st.code(f"{step['args']['expression']} = {result['result']:,.10g}", language=None)
    elif step["tool"] == "search_documents":
        for hit in result["results"]:
            st.markdown(f"**{hit['cite']}**")
            st.text(" ".join(hit["text"].split())[:250] + "...")
    elif step["tool"] == "web_search":
        for row in result["results"]:
            st.text(row["title"])
            st.caption(row["url"])
            st.text(" ".join(row["snippet"].split())[:250])
    else:
        for value in result.values():
            st.markdown(value)


def show(turn):
    st.chat_message("user").write(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        for i, step in enumerate(turn["trace"], 1):
            mark = "✅" if step["ok"] else "⚠️"
            with st.expander(f"{mark} Step {i}: {step['tool']} ({step['ms']} ms)"):
                show_result(step)
        if turn["report"]:
            st.download_button(
                "Download report", turn["report"], "report.md", key=f"report-{turn['id']}"
            )
        st.caption(f"Total time: {turn['latency_ms'] / 1000:.1f} s")


st.title("DocAgent")
st.markdown(
    "A **LangGraph research agent** that answers multi-step questions over PDFs and the web. "
    "It searches documents and the web, calculates, summarises, compares and writes reports, "
    "showing each step and citing its sources. Sample research papers are included, "
    "so you can try it without uploading anything."
)
st.caption("Don't upload private files: text and search queries go to external services.")

with st.sidebar:
    files = st.file_uploader("PDFs (up to 10)", type="pdf", accept_multiple_files=True)
    if st.button("Index uploads") and files:
        try:
            if len(files) > 10:
                raise ValueError("Upload at most 10 files")
            store = Store(tempfile.mkdtemp())  # never write into the shared sample index
            for f in files:
                add_pdf(store, f.name, f.getvalue())
            st.session_state.update(store=store, turns=[], citations=[])
            st.success(f"Indexed {len(files)} file(s)")
        except Exception as exc:
            st.error(str(exc))

    uploaded = st.session_state.get("store")
    if uploaded:
        st.subheader("Your documents")
        names = list(uploaded.documents())
    else:
        st.subheader("Sample documents ready")
        names = sorted(p.name for p in SAMPLES.glob("*.pdf"))
    for name in names:
        st.caption(name)

turns = st.session_state.setdefault("turns", [])
citations = st.session_state.setdefault("citations", [])
for turn in turns:
    show(turn)

question = st.chat_input("Give DocAgent a task")
if not turns:
    st.subheader("Try an example")
    for example in EXAMPLES:
        if st.button(example):
            question = example

if question:
    try:
        store = st.session_state.get("store") or sample_store()
        llm = get_llm()
        tools = build_tools(store, llm)
        with st.spinner("Working..."):
            state = run_agent(
                build_graph(llm, tools),
                question,
                [(t["question"], t["answer"]) for t in turns],
                citations,
            )
        wants_report = "report" in question.lower() or any(
            step["tool"] == "make_report" for step in state["trace"]
        )
        report = state["answer"] if wants_report else None
        st.session_state.citations = state["citations"]
        turns.append(
            {
                "id": len(turns),
                "question": question,
                "answer": state["answer"],
                "trace": state["trace"],
                "report": report,
                "latency_ms": state["latency_ms"],
            }
        )
        st.rerun()
    except Exception as exc:
        st.error(str(exc))
