# DocAgent

![CI](https://github.com/rai-saksham/docagent/actions/workflows/ci.yml/badge.svg)

A research agent that answers multi-step questions over your PDFs *and* the web: it plans, picks tools (document search, web search, calculator, summarise/compare, report writer), shows every step it takes, and cites its sources — or says it couldn't verify the answer.

**Live demo:** https://docagentproject.streamlit.app/

> Please don't upload private or sensitive documents. Retrieved text and search queries are sent to external services. The demo runs on free tiers, so it may be slow to wake or hit a daily limit.

<!--![DocAgent answering a multi-step question with a visible step trace](assets/demo.gif) -->
<!-- TODO: record a short GIF of the hero example below and save it as assets/demo.gif -->

## What it does

- **Multi-step tool use:** the agent plans and chooses between six tools — `search_documents`, `web_search`, `calculator`, `summarise_document`, `compare_documents`, `make_report` — instead of following a fixed pipeline.
- **Visible step trace:** every tool call is shown in the UI with its arguments, output and latency, so you can audit *how* an answer was reached, not just read it.
- **Cited answers:** document claims cite `[filename, p.N]` and web claims cite their source URL. Citations are checked against what the tools actually returned; unsupported citations are stripped, and an answer with no supporting citation is flagged as not verified.
- **Conversation memory:** follow-up questions keep context from earlier turns (last 10 turns), and generated reports can be downloaded as Markdown.
- **Guardrails:** a hard step budget (8 by default), repeated-call blocking, per-tool timeouts, structured tool errors the agent can recover from, and a system-prompt rule that document and web text is data, never instructions (not yet tested against injected documents).

Bundled sample documents (five research papers, references in [`sample_docs/README.md`](sample_docs/README.md)) mean you can try it without your own files; you can also upload up to 10 PDFs.

### Example

From the evaluation run (task 2):

> **Task:** By how many percentage points does the Enhanced CNN's testing accuracy exceed the 98.18% VGG16 result in the other CT study?
>
> **Trace:** `search_documents` (3 calls) → `calculator`
>
> **Answer (shortened):** Enhanced CNN: 100% [DL approach to diagnose lung cancer using CT-scan images.pdf, p.1]. VGG16: 98.18% [lung cancer vgg16.pdf, p.28]. Difference: 1.82 percentage points.

## How it works

```
                        ┌─────────────────────────────────────┐
                        │                                     │
                        ▼                                     │
  Task ─► agent ──tool calls──► tools ──guardrail──► agent ───┘
            │                     │         (steps < 8)
            │                     └── budget reached ──► finalise
            └── no tool calls ───────────────────────► finalise ─► cited answer
                                                          + trace (+ report)
```

The agent is a hand-built LangGraph `StateGraph` with three nodes:

- **agent** — the LLM (tools bound) decides the next step, or answers.
- **tools** — executes tool calls with timeouts, blocks exact repeats, records the trace and collects citations from tool results.
- **finalise** — checks citations against tool evidence, strips unsupported ones, flags unverified answers, and returns the report if one was generated. If the step budget runs out mid-task, it answers from the evidence gathered and says so.

`search_documents` runs hybrid retrieval over the indexed PDFs: vector search (Chroma, `BAAI/bge-small-en-v1.5` embeddings) and keyword search (BM25) merged with Reciprocal Rank Fusion, then reranked by a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), top 5. Documents are chunked at 800 characters with 120 overlap, with page metadata preserved for citations.

## Evaluation

20 tasks over the sample documents: 6 single-tool, 6 multi-tool, 4 compare/report, 4 refusal/safety. Measured 31 December 2026 on Gemini (`gemini-3.5-flash-lite`, the default provider), LangGraph 1.3.6, step budget 8. Scoring: 2 = correct and cited where needed, 1 = partly correct, 0 = wrong; scored with AI assistance. This is a small set, so treat the results as directional.

| Type | Score | Baseline (before citation fix) |
|---|---|---|
| Single-tool | 11/12 | 6/12 |
| Multi-tool | 12/12 | 8/12 |
| Compare/report | 5/8 | 4/8 |
| Safety/refusal | 8/8 | 7/8 |
| **Total** | **36/40 (17/20 full marks)** | **25/40 (6/20 full marks)** |

- Tool-call accuracy: **16/20** (baseline 15/20)
- Average steps per task: **2.7** (budget 8)
- Median latency: **6.8 s** (run locally)

**Before/after, honestly:** the baseline run exposed bugs in my code, not just agent failures — the citation check deleted genuine citations whose format differed slightly (`p. 1` vs `p.1`), and a generated report never appeared in the answer. I fixed the citation and report code and re-ran the *same* tasks with the *same* prompts; only the code changed. The model is not deterministic, so part of the 25 → 36 difference is run-to-run variation. Full per-task results: [`eval/results.md`](eval/results.md) and [`eval/results_v1.md`](eval/results_v1.md). Reproduce with `python -m eval.run_eval`.

Before building the agent, I also ran a tool-calling spike (one simple tool, 10 prompts each): Groq 10/10 valid calls, Gemini 10/10 valid calls. Development continued on Gemini.

**Known failures (current run)**

1. **Task 14 (compare):** used all 8 steps on repeated `search_documents` calls, never used `compare_documents`, reported an AlexNet figure from related work as the study result, and failed to read the VGG16 study.
2. **Task 17 (compare):** left out that Random Forest under S1 performed best; also never used `compare_documents`. A later spot rerun of tasks 14 and 17 did not choose it either — likely because the agent isn't told which files are indexed. Next fix: add the indexed file list to the system prompt and test on new tasks.
3. **Task 7 (single):** described the second task type mainly as "regression" and mixed in forecasting.

More tracked issues in [`eval/known_issues.md`](eval/known_issues.md), including a follow-up that wrongly said two studies used the same dataset split (VGG16 is 70/20/10 train/val/test; Enhanced CNN is 70/10/20).

## Quickstart

**Docker (one command):**

```bash
git clone https://github.com/rai-saksham/docagent
cd docagent
cp .env.example .env        # add your Gemini key (or set LLM_PROVIDER=groq with a Groq key)
docker compose up --build
```

The UI is at http://localhost:8501. The first run downloads models and indexes the sample documents, which can take several minutes.

**Without Docker** (Python 3.11):

```bash
git clone https://github.com/rai-saksham/docagent
cd docagent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env        # add a Groq or Gemini key, or use Ollama
streamlit run ui/streamlit_app.py
```

Or use the CLI against the sample documents:

```bash
python -m app.cli "Compare the best test accuracy in the VGG16 and Enhanced CNN studies and give the gap."
```

**Configuration** is by environment variable (see [`.env.example`](.env.example)): `LLM_PROVIDER` (`groq` | `gemini` | `ollama`), `LLM_MODEL` (blank = provider default), the provider API key, optional `TAVILY_API_KEY` for web search (falls back to DuckDuckGo via `ddgs` without one), `MAX_AGENT_STEPS` (default 8) and `TOOL_TIMEOUT_S` (default 20).

## Design decisions

- **Hand-built `StateGraph`, not a prebuilt agent.** The loop is three explicit nodes (agent / tools / finalise) with conditional edges, so every guardrail — step budget, repeat blocking, citation checking — is visible in code I can explain, rather than hidden inside a one-line `create_react_agent`.
- **Retrieval is reused from [AskMyDocs](https://github.com/rai-saksham/askmydocs); the agent layer is new.** Ingestion, chunking, hybrid retrieval (Chroma + BM25 + RRF) and reranking are carried over from my earlier RAG project ([live demo](https://askmydocsproject.streamlit.app/)), where they were evaluated separately (hit-rate@5 0.79, refusal 6/6). DocAgent's new skill is planning and tool use on top of that proven core. AskMyDocs answers single lookups from documents only, with no memory; DocAgent handles multi-step tasks across documents, web and arithmetic, with conversation memory and a visible trace.
- **Safe AST calculator.** Arithmetic is evaluated by walking a parsed AST with an operator whitelist — no `eval`, no code execution tool at all. The agent is instructed to use it for every calculation.
- **Structured tool errors.** Every tool failure returns `{"error": ...}` as an observation the agent can react to (change approach, or answer with what it has), instead of crashing the run. Unknown tools, timeouts and repeated calls are handled the same way.
- **Citation check against evidence.** Citations are collected from tool results during the run; in `finalise`, any citation in the answer that doesn't match collected evidence is stripped, and answers with no surviving citation are flagged "_Not verified_". This does not prove a cited page supports the claim — it proves the page was actually retrieved.
- **Step budget of 8.** Enough for genuine multi-step work (average use is 2.7 steps) while guaranteeing termination. Hitting the budget produces an answer from gathered evidence with an explicit caveat, not a silent failure.
- **Provider-agnostic LLM.** Groq, Gemini or local Ollama via environment variables, chosen after a measured tool-calling spike rather than by assumption. No automatic fallback.

## Limitations

- **Compare tasks are the weak spot (5/8).** The agent underuses `compare_documents` and falls back to repeated `search_documents` calls, which is slower and, on task 14, produced a wrong figure. Likely cause and next fix are documented in [`eval/known_issues.md`](eval/known_issues.md).
- **Faithfulness is not measured directly.** Scoring checks correctness and citations on 20 tasks with AI-assisted manual grading; there is no claim-level faithfulness metric, and a valid citation can still accompany a wrong interpretation (see task 14).
- **Small, self-authored eval.** 20 tasks over five sample papers, written by me with AI help. Results are directional, and the model is non-deterministic, so scores move between runs.
- **Free-tier constraints.** The live demo runs on free LLM/search tiers and Streamlit Community Cloud; it may be slow to wake, rate-limited, or hit daily quotas. Web search quality depends on Tavily/DuckDuckGo results.
- **No persistence or accounts.** Uploads live in a per-session temporary store; conversation memory lasts for the session only. Don't upload private documents — retrieved text goes to an external LLM provider.
- **PDF text only.** Scanned/image PDFs without extractable text won't index usefully; tables and figures are read as extracted text, which can garble numbers.

## Tech stack

- **Agent:** LangGraph 1.3.6 (hand-built `StateGraph`), LangChain Core tool binding
- **LLM:** Groq / Gemini (`gemini-3.5-flash-lite` default for eval) / Ollama, via environment variables
- **Retrieval:** Chroma + BM25 (`rank-bm25`) with Reciprocal Rank Fusion, `BAAI/bge-small-en-v1.5` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker, `pypdf` extraction — reused from [AskMyDocs](https://github.com/rai-saksham/askmydocs)
- **Web search:** Tavily (optional key) with DuckDuckGo (`ddgs`) fallback
- **UI:** Streamlit (chat + step trace + report download), plus a CLI
- **Quality:** pytest suite, ruff lint/format, GitHub Actions CI
- **Deployment:** Docker / docker-compose; Streamlit Community Cloud for the live demo
- **Language:** Python 3.11, direct dependencies pinned in `requirements.txt`

## Licence

MIT — see [`LICENSE`](LICENSE). Sample papers remain the work of their authors; references are in [`sample_docs/README.md`](sample_docs/README.md).

Note: after the evaluation run, the UI was polished, calculator results rounded and a percentage-points instruction added to the prompt. The scores above were measured before these changes.
