#!/usr/bin/env python3
"""Runs several prompting settings on the same questions with ONE model load and prints a comparison table.

  python compare.py --data ../data/train --model Qwen/Qwen3-8B --limit 30
Paths may be left out on Kaggle: --data and --model are then searched for under /kaggle/input.
"""
import argparse
import glob
import json
import pathlib
import sys
import time

import fewshot
import llm
import run_eval
import tokens
from preprocess import process_split
from score import score

# name: (reasoning, shots, votes)
CONFIGS = {
    "direct": ("direct", 0, 1),
    "cot": ("cot", 0, 1),
    "cot+fewshot": ("cot", 3, 1),
    "cot+fewshot+vote": ("cot", 3, 5),
}


def find_one(patterns, what):
    for pattern in patterns:
        hits = sorted(glob.glob(pattern, recursive=True))
        if hits:
            print(f"{what}: {hits[0]}", flush=True)
            return hits[0]
    sys.exit(f"cannot find {what}; pass it explicitly")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--out", default="/kaggle/working/compare")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--configs", default=",".join(CONFIGS), help="comma separated names from: " + ", ".join(CONFIGS))
    parser.add_argument("--context-window", type=int, default=16384)
    parser.add_argument("--catalog-tokens", type=int, default=4000)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    if not args.data:
        q = find_one(["/kaggle/input/**/train/questions.jsonl", "/kaggle/input/**/questions.jsonl"], "data")
        args.data = str(pathlib.Path(q).parent)
    if not args.model:
        c = find_one(["/kaggle/input/models/**/config.json", "/kaggle/input/**/config.json"], "model")
        args.model = str(pathlib.Path(c).parent)

    split, out = pathlib.Path(args.data).resolve(), pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    questions = run_eval.load_jsonl(split / "questions.jsonl")[:args.limit]
    refs = {r["id"]: r for r in run_eval.load_jsonl(split / "answers.jsonl")}
    examples = fewshot.load_examples(split)
    process_split(split, out / "tables")
    tokenizer, model = llm.load_model(args.model)
    tok = tokens.load(args.model)

    rows = []
    for name in args.configs.split(","):
        reasoning, shots, votes = CONFIGS[name]
        run = argparse.Namespace(**vars(args), instructions=str(run_eval.ROOT / "instructions.md"), reasoning=reasoning,
                                 shots=shots, votes=votes, vote_k=2, vote_temperature=0.6, temperature=0.0, seed=0)
        start, values = time.time(), []
        for q in questions:
            session = run_eval.solve(q, split, out / "tables", tok, tokenizer, model, run, examples)
            final = session["final"] or {}
            line = {"id": q["id"], "type": final.get("type", "abstain"), "answer": final.get("answer")}
            values.append(score(line, refs[q["id"]]))
        row = {"config": name, "n": len(values), "right": values.count(1), "wrong": values.count(-1),
               "abstain": values.count(0), "PA": round(sum(values) / max(len(values), 1), 3),
               "seconds": round(time.time() - start)}
        rows.append(row)
        (out / "compare.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
        print("DONE", row, flush=True)

    print("\n%-20s %4s %6s %6s %8s %7s %8s" % ("config", "n", "right", "wrong", "abstain", "PA", "seconds"))
    for r in rows:
        print("%-20s %4d %6d %6d %8d %7.3f %8d" % (r["config"], r["n"], r["right"], r["wrong"], r["abstain"], r["PA"], r["seconds"]))


if __name__ == "__main__":
    main()
