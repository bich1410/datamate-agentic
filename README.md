# datamate-agentic

A personal project: a data question-answering agent for small Vietnamese businesses, built as
**agent = LLM + harness**. It re-implements the approach of team Fuho's
[zaic2026-datamate](https://github.com/zaic-fuho/zaic2026-datamate) (Zalo AI Challenge 2026, DataMate track)
with a self-written Python harness and an open ~8B model on Kaggle 2xT4.

The project grows with the Stanford CME295 course: each lecture adds only what it explains.

| Lecture | Added |
|---|---|
| 1. Transformers | `tokens.py`, `llm.py` (generation loop), prompt + token budget, `lab/` |
| 2. Large language models | few-shot examples, chain of thought, self-consistency voting, scoring, architecture report, `lab/` |

## Layout

| Path | What it is |
|---|---|
| `harness/predict.py` | Entry point: answers every question, writes `result/submission.jsonl` |
| `harness/run_eval.py` | One question: build the prompt, run one or several attempts, vote |
| `harness/fewshot.py` | Few-shot examples taken from solved questions of other businesses |
| `harness/llm.py` | Model loading and the token-by-token generation loop |
| `harness/tokens.py` | Count, clip and inspect tokens |
| `harness/preprocess.py` | Raw business files -> Parquet tables + `catalog.md` |
| `harness/instructions.md` | System instructions (the rulebook of the dataset is appended) |
| `harness/score.py` | Answer format check, answer comparison, score |
| `lab/` | Small from-scratch experiments (BPE, self-attention, decoder block, MoE, scaling law) |

## Run

`pip install -r requirements.txt`, then from the `harness` folder:
`python predict.py --data ../data/train --result ../result --model Qwen/Qwen3-8B --limit 5`
(add `--reasoning cot --shots 3 --votes 5` to try the lecture-2 prompting).