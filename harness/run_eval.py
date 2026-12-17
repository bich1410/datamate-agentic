#!/usr/bin/env python3
"""One question -> prompt -> one or several model attempts -> one answer."""
import json
import pathlib

import fewshot
import llm
import tokens
from score import is_correct, valid_format

ROOT = pathlib.Path(__file__).resolve().parent

# How the model should reason before its final JSON line (--reasoning).
REASONING = {
    "direct": "Do not explain. Output only the final JSON line.",
    "cot": ("Think step by step before answering, in a few short lines: 1) the question in standard Vietnamese, "
            "2) the metric and the exact first and last date, 3) the table and columns that hold it and whether "
            "the catalog is enough, 4) the answer. Then the final JSON line."),
    "thinking": "End with the final JSON line.",  # the model first reasons in its own trained thinking mode
}


def load_jsonl(path):
    rows = []
    for line in open(path, encoding="utf-8-sig"):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                print(f"{path}: skipped a malformed line: {line[:80]!r}", flush=True)
    return rows


def final_json(text):
    """The last JSON object in the model's text (its final answer line), or None."""
    text = (text or "").split("</think>")[-1]
    for line in reversed(text.strip().splitlines()):
        line = line.strip().strip("`")
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    start = text.rfind('{"type"')  # the answer may be spread over several lines
    if start >= 0:
        try:
            return json.JSONDecoder().raw_decode(text[start:])[0]
        except ValueError:
            pass
    return None


def read_or(path, fallback=""):
    return path.read_text(encoding="utf8") if path.exists() else fallback


def system_prompt(split, instructions):
    """Shared by every question: the instructions and the dataset's rulebook."""
    return pathlib.Path(instructions).read_text(encoding="utf8").rstrip() + "\n\n" + read_or(split / "rulebook.md")


def question_prompt(q, split, tables, tok, catalog_tokens):
    """Everything specific to one question. The catalog is cut to catalog_tokens tokens."""
    readme = read_or(split / "data" / q["business_id"] / "README.md")
    catalog = read_or(tables / q["business_id"] / "catalog.md", "(no catalog)")
    catalog = tokens.clip_tokens(tok, catalog, catalog_tokens)
    return (f"Today (as_of_date): {q['as_of_date']}\n\nREADME of this business:\n{readme}\n\n"
            f"{catalog}\n\nQuestion: {q['question']}")


def build_messages(q, split, tables, tok, args, examples):
    """System (shared) + few-shot turns + this question. Also returns the parts, for the token table."""
    system = system_prompt(split, args.instructions)
    shots = fewshot.messages(fewshot.pick(examples, q, args.shots, args.seed)) if args.shots else []
    user = question_prompt(q, split, tables, tok, args.catalog_tokens) + "\n\n" + REASONING[args.reasoning]
    parts = {"system": system, "examples": "\n".join(m["content"] for m in shots), "question": user}
    return [{"role": "system", "content": system}, *shots, {"role": "user", "content": user}], parts


def run_session(messages, tokenizer, model, args, temperature, seed):
    """One attempt: generation -> parsed answer."""
    text, info = llm.generate(tokenizer, model, messages, max_new_tokens=args.max_new_tokens, temperature=temperature,
                              seed=seed, enable_thinking=args.reasoning == "thinking")
    return {"pred": final_json(text), "text": text, "info": info}


def answered(pred):
    """An attempt that gave a real answer (unanswerable counts) in a valid format."""
    return isinstance(pred, dict) and pred.get("type") not in (None, "abstain") and valid_format(pred)


def agree(a, b):
    """True when two attempts would be scored as the same answer."""
    return a.get("type") == b.get("type") and is_correct(b, a)


def vote_groups(preds):
    """Groups the answered attempts that agree, largest group first."""
    groups = []
    for pred in filter(answered, preds):
        for group in groups:
            if agree(group[0], pred):
                group.append(pred)
                break
        else:
            groups.append([pred])
    return sorted(groups, key=len, reverse=True)


def solve(q, split, tables, tok, tokenizer, model, args, examples):
    """--votes 1: one attempt. --votes N: self-consistency, N sampled attempts with their own seeds, then a vote.

    The answer is kept only when at least --vote-k attempts agree and no other group is as large; otherwise abstain.
    """
    messages, parts = build_messages(q, split, tables, tok, args, examples)
    print(f"{q['id']}\n{tokens.budget_table(tok, parts, args.context_window)}", flush=True)
    need = sum(tokens.count(tok, text) for text in parts.values()) + args.max_new_tokens + 8 * len(messages) + 32
    if need > args.context_window:
        return {"final": None, "stage": f"skipped: needs {need} tokens, window is {args.context_window}", "attempts": []}
    if args.votes <= 1:
        attempt = run_session(messages, tokenizer, model, args, args.temperature, args.seed)
        return {"final": attempt["pred"], "stage": "single", "attempts": [attempt]}
    attempts = [run_session(messages, tokenizer, model, args, args.vote_temperature, 1000 + i) for i in range(args.votes)]
    groups = vote_groups([a["pred"] for a in attempts])
    top = groups[0] if groups else []
    if len(top) >= args.vote_k and not (len(groups) > 1 and len(groups[1]) == len(top)):
        return {"final": top[0], "stage": f"vote {len(top)} of {args.votes}", "attempts": attempts}
    return {"final": {"type": "abstain"}, "stage": f"split {len(top)} of {args.votes}", "attempts": attempts}