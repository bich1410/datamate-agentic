# datamate-agentic

A personal project: a data question-answering agent for small Vietnamese businesses, built as
**agent = LLM + harness**. It re-implements the approach of team Fuho's
[zaic2026-datamate](https://github.com/zaic-fuho/zaic2026-datamate) (Zalo AI Challenge 2026, DataMate track)
with a self-written Python harness and an open ~9B model on Kaggle 2xT4.

The project grows with the Stanford CME295 course: each lecture adds only what it explains.

| Lecture | Added |
|---|---|
| 1. Transformers | `tokens.py`, `llm.py` (generation loop), prompt + token budget, `lab/` |
| 2. Large language models | few-shot examples, chain of thought, self-consistency voting, scoring, architecture report, `lab/` |
| 6. Agentic LLMs | tools + permission check (`tools.py`), ReAct loop with compaction (`agent.py`), RAG over the rulebook (`rag.py`); few-shot removed |

## Layout

| Path | What it is |
|---|---|
| `harness/predict.py` | Entry point: answers every question, writes `result/submission.jsonl` |
| `harness/run_eval.py` | One question: build the prompt, run one or several agent attempts, vote |
| `harness/agent.py` | The agent loop: generate, parse tool calls, run them, compact the conversation |
| `harness/tools.py` | Tool definitions, permission check, persistent Python kernel, answer check |
| `harness/rag.py` | Rulebook chunks, BM25 / embedding / hybrid retrieval, reranking, retrieval metrics |
| `harness/llm.py` | Model loading and the token-by-token generation loop |
| `harness/tokens.py` | Count, clip and inspect tokens |
| `harness/preprocess.py` | Raw business files -> Parquet tables + `catalog.md` |
| `harness/instructions.md` | System instructions (the rulebook of the dataset is appended, or retrieved) |
| `harness/score.py` | Answer format check, answer comparison, score |
| `lab/` | Small from-scratch experiments (BPE, self-attention, decoder block, MoE, scaling law) |

## Run

`pip install -r requirements.txt`, then from the `harness` folder:
`python predict.py --data ../data/train --result ../result --model <model folder> --limit 5`
(the model used from lecture 6 on is Ornith-1.5-9B; add `--votes 5` for self-consistency,
`--compaction summarize` or `--rules retrieved` to try the lecture-6 context management).