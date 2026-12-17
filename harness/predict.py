#!/usr/bin/env python3
"""Answers every question of a split and writes result/submission.jsonl.

Run from the harness folder:
  python predict.py --data ../data/train --result ../result --model <model folder> --limit 5
  python predict.py ... --votes 5 --compaction summarize --rules retrieved
Lecture 6: every question is answered by an agent with tools (python, search_rules, submit_answer).
When the split has answers.jsonl (the train split), the run is also scored and result/summary.json is written.
"""
import argparse
import json
import os
import pathlib
import time

import llm
import run_eval
import tokens
from preprocess import process_split
from rag import RuleIndex
from score import score, valid_format

SUBMITTED = {"number", "percent", "string", "date", "boolean", "list", "table", "unanswerable"}
SETTINGS = ("reasoning", "votes", "vote_k", "vote_temperature", "temperature", "catalog_tokens", "max_new_tokens",
            "max_steps", "tool_tokens", "compact_at", "compaction", "keep_turns", "rules", "spotlight", "rag_k",
            "embedder", "reranker")


def submission_line(question_id, final):
    final = final or {}
    kind = final.get("type")
    if kind == "unanswerable":
        return {"id": question_id, "type": kind, "reason": str(final.get("reason", ""))[:300]}
    if kind in SUBMITTED and valid_format(final):
        return {"id": question_id, "type": kind, "answer": final.get("answer")}
    return {"id": question_id, "type": "abstain"}


def write_submission(path, lines):
    """Rewritten after every question, atomically: a stop at any time keeps every answer so far."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines.values()), encoding="utf8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/train")
    parser.add_argument("--result", default="../result")
    parser.add_argument("--work", default="", help="default: <result>/work")
    parser.add_argument("--model", required=True, help="Hugging Face repo id or local folder")
    parser.add_argument("--instructions", default=str(run_eval.ROOT / "instructions.md"))
    parser.add_argument("--context-window", type=int, default=32768)
    parser.add_argument("--catalog-tokens", type=int, default=4000, help="longest catalog shown to the model, in tokens")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="per step (reasoning + tool call)")
    parser.add_argument("--reasoning", choices=sorted(run_eval.REASONING), default="thinking")
    # the agent loop
    parser.add_argument("--max-steps", type=int, default=12, help="model turns per attempt before it abstains")
    parser.add_argument("--tool-tokens", type=int, default=2000, help="longest tool output shown to the model")
    parser.add_argument("--code-timeout", type=int, default=60, help="seconds per python call")
    parser.add_argument("--compact-at", type=int, default=24000, help="compact the conversation above this many tokens (0: never)")
    parser.add_argument("--compaction", choices=["delete", "window", "summarize"], default="delete")
    parser.add_argument("--keep-turns", type=int, default=3, help="recent steps that compaction never touches")
    # retrieval over the rulebook
    parser.add_argument("--rules", choices=["full", "retrieved"], default="full", help="whole rulebook in the prompt, or only retrieved rows")
    parser.add_argument("--spotlight", type=int, default=1, help="1: quote the best-matching rule rows beside the question")
    parser.add_argument("--rag-k", type=int, default=5, help="rule rows per search")
    parser.add_argument("--embedder", default="", help="dense retrieval model, e.g. BAAI/bge-m3 (default: BM25 only)")
    parser.add_argument("--reranker", default="", help="cross-encoder, e.g. BAAI/bge-reranker-v2-m3")
    # voting (lecture 2)
    parser.add_argument("--votes", type=int, default=1, help="attempts per question; more than 1 = self-consistency")
    parser.add_argument("--vote-k", type=int, default=2, help="answer only when this many attempts agree")
    parser.add_argument("--vote-temperature", type=float, default=0.6)
    parser.add_argument("--temperature", type=float, default=0.0, help="for the single attempt of --votes 1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="first N questions, for testing")
    parser.add_argument("--ids-file", default="", help="only these question ids, one per line")
    args = parser.parse_args()

    split, result = pathlib.Path(args.data).resolve(), pathlib.Path(args.result).resolve()
    work = pathlib.Path(args.work).resolve() if args.work else result / "work"
    (result / "logs").mkdir(parents=True, exist_ok=True)
    questions = run_eval.load_jsonl(split / "questions.jsonl")
    if args.ids_file:
        keep = set(pathlib.Path(args.ids_file).read_text().split())
        questions = [q for q in questions if q["id"] in keep]
    questions = questions[:args.limit] if args.limit else questions
    refs = {r["id"]: r for r in run_eval.load_jsonl(split / "answers.jsonl")} if (split / "answers.jsonl").exists() else {}
    print(f"{len(questions)} questions, scored: {bool(refs)}", flush=True)

    # Crash safety: a complete all-abstain file exists before any model work.
    lines = {q["id"]: submission_line(q["id"], None) for q in questions}
    write_submission(result / "submission.jsonl", lines)

    process_split(split, work / "tables")
    index = RuleIndex(run_eval.read_or(split / "rulebook.md"), args.rag_k, args.embedder or None, args.reranker or None)
    print(f"rulebook: {len(index.chunks)} chunks", flush=True)
    tokenizer, model = llm.load_model(args.model)
    tok = tokens.load(args.model)
    print(llm.describe_model(model, args.context_window), flush=True)

    start, scores = time.time(), {}
    for number, q in enumerate(questions, 1):
        session = run_eval.solve(q, split, work / "tables", tok, tokenizer, model, index, args, result / "logs")
        lines[q["id"]] = submission_line(q["id"], session["final"])
        write_submission(result / "submission.jsonl", lines)
        if q["id"] in refs:
            scores[q["id"]] = score(lines[q["id"]], refs[q["id"]])
        log = {"id": q["id"], "question": q["question"], "final": lines[q["id"]], "score": scores.get(q["id"]),
               "reference": refs.get(q["id"]), **session}
        (result / "logs" / f"q_{q['id']}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf8")
        steps = sum(len(a["steps"]) for a in session["attempts"])
        print(f"[{number}/{len(questions)}] {q['id']} -> {lines[q['id']]['type']}  {session['stage']}  steps {steps}"
              f"  score {scores.get(q['id'])}  total {time.time() - start:.0f}s", flush=True)

    if scores:
        values = list(scores.values())
        summary = {"n": len(values), "right": values.count(1), "wrong": values.count(-1), "abstain": values.count(0),
                   "PA": round(sum(values) / len(values), 3), "seconds": round(time.time() - start),
                   "settings": {k: getattr(args, k) for k in SETTINGS}}
        (result / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()