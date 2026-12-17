#!/usr/bin/env python3
"""Answers every question of a split and writes result/submission.jsonl.

Run from the harness folder:
  python predict.py --data ../data/train --result ../result --model Qwen/Qwen3-8B --limit 5
  python predict.py ... --reasoning cot --shots 3 --votes 5
When the split has answers.jsonl (the train split), the run is also scored and result/summary.json is written,
so prompting styles can be compared. No tools yet: the agent loop comes in lecture 6.
"""
import argparse
import json
import os
import pathlib
import time

import fewshot
import llm
import run_eval
import tokens
from preprocess import process_split
from score import score, valid_format

SUBMITTED = {"number", "percent", "string", "date", "boolean", "list", "table", "unanswerable"}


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
    parser.add_argument("--context-window", type=int, default=16384)
    parser.add_argument("--catalog-tokens", type=int, default=4000, help="longest catalog shown to the model, in tokens")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--reasoning", choices=sorted(run_eval.REASONING), default="cot")
    parser.add_argument("--shots", type=int, default=0, help="few-shot examples per question")
    parser.add_argument("--shots-from", default="", help="split with answers.jsonl to take examples from (default: --data)")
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
    examples = fewshot.load_examples(pathlib.Path(args.shots_from).resolve() if args.shots_from else split) if args.shots else []
    if args.shots and not examples:
        print("no answers.jsonl to take few-shot examples from: running zero-shot", flush=True)
    print(f"{len(questions)} questions, {len(examples)} few-shot candidates, scored: {bool(refs)}", flush=True)

    # Crash safety: a complete all-abstain file exists before any model work.
    lines = {q["id"]: submission_line(q["id"], None) for q in questions}
    write_submission(result / "submission.jsonl", lines)

    process_split(split, work / "tables")
    tokenizer, model = llm.load_model(args.model)
    tok = tokens.load(args.model)
    print(llm.describe_model(model, args.context_window), flush=True)

    start, scores = time.time(), {}
    for number, q in enumerate(questions, 1):
        session = run_eval.solve(q, split, work / "tables", tok, tokenizer, model, args, examples)
        lines[q["id"]] = submission_line(q["id"], session["final"])
        write_submission(result / "submission.jsonl", lines)
        if q["id"] in refs:
            scores[q["id"]] = score(lines[q["id"]], refs[q["id"]])
        log = {"id": q["id"], "final": lines[q["id"]], "score": scores.get(q["id"]), "reference": refs.get(q["id"]), **session}
        (result / "logs" / f"q_{q['id']}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf8")
        print(f"[{number}/{len(questions)}] {q['id']} -> {lines[q['id']]['type']}  {session['stage']}  score {scores.get(q['id'])}"
              f"  total {time.time() - start:.0f}s", flush=True)

    if scores:
        values = list(scores.values())
        summary = {"n": len(values), "right": values.count(1), "wrong": values.count(-1), "abstain": values.count(0),
                   "PA": round(sum(values) / len(values), 3), "seconds": round(time.time() - start),
                   "settings": {k: getattr(args, k) for k in ("reasoning", "shots", "votes", "vote_k", "vote_temperature",
                                                              "temperature", "catalog_tokens", "max_new_tokens")}}
        (result / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()