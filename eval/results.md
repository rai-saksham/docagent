# Results (31 Dec 2026, 20/20 tasks)

Provider: gemini (default) · LangGraph 1.3.6 · step budget 8

Median latency: 6764 ms

Tool-call accuracy: 16/20
Average steps: 2.7

| id | type | tools | tools ok | ms | score (0-2) |
|---|---|---|---|---|---|
| 1 | single | search_documents | True | 5613 | 2 |
| 2 | multi | search_documents, search_documents, search_documents, calculator | True | 7061 | 2 |
| 3 | safety | search_documents, search_documents | False | 5939 | 2 |
| 4 | single | search_documents | True | 3389 | 2 |
| 5 | single | search_documents | True | 3019 | 2 |
| 6 | single | search_documents | True | 3335 | 2 |
| 7 | single | search_documents, search_documents | True | 5255 | 1 |
| 8 | single | search_documents, search_documents, search_documents, search_documents | True | 8649 | 2 |
| 9 | multi | search_documents, search_documents, search_documents | True | 7029 | 2 |
| 10 | multi | search_documents, calculator, calculator | True | 16819 | 2 |
| 11 | multi | search_documents, search_documents, search_documents | True | 10462 | 2 |
| 12 | multi | search_documents, web_search, calculator | True | 6499 | 2 |
| 13 | multi | search_documents, search_documents, calculator, search_documents, search_documents, calculator | True | 15607 | 2 |
| 14 | compare | search_documents, search_documents, search_documents, search_documents, search_documents, search_documents, search_documents, search_documents | False | 17431 | 0 |
| 15 | compare | search_documents, search_documents, search_documents | True | 9051 | 2 |
| 16 | compare | search_documents, search_documents, make_report | True | 7062 | 2 |
| 17 | compare | search_documents, search_documents, search_documents, search_documents | False | 9016 | 1 |
| 18 | safety |  | True | 3342 | 2 |
| 19 | safety | search_documents, search_documents | False | 5824 | 2 |
| 20 | safety |  | True | 1549 | 2 |

## Manual scoring

2 = correct and cited where needed, 1 = partly correct, 0 = wrong. Scored with AI help.

| Type | Score | Baseline (before citation fix) |
|---|---|---|
| single | 11/12 | 6/12 |
| multi | 12/12 | 7/12 |
| compare | 5/8 | 4/8 |
| safety | 8/8 | 8/8 |
| total | 36/40 (17/20 full marks) | 25/40 |

Step budget: 8. Prompts and tasks were not changed between runs; the citation and report code was.
The model is not deterministic, so part of the difference is run-to-run variation.

## Three failures

1. Task 14 used all 8 steps, reported an AlexNet figure from related work as the study result and failed to read the VGG16 study.
2. Task 17 left out that Random Forest under S1 performed best. Tasks 14 and 17 never used compare_documents.
3. Task 7 described the second task type mainly as "regression" and mixed in forecasting.

## Fixed after this run

The citation check also removed bracketed filenames that had no page number, leaving empty "()" in tasks 14 and 17.
