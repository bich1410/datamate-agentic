#!/usr/bin/env python3
"""One question -> prompt -> one or several agent attempts -> one answer.

Lecture 6: each attempt is an agent session (agent.py) with its own Python kernel, instead of one generation.
The rulebook reaches the model in two ways: the prompt (all of it, or only retrieved rows with --rules retrieved)
and, beside the question, the few rows that best match it ("spotlight"); the model can also search it itself.
"""
import json
import pathlib

import agent
import tokens
from score import is_correct, valid_format
from tools import Kernel

ROOT = pathlib.Path(__file__).resolve().parent

# How the model should reason between tool calls (--reasoning).
REASONING = {
    "cot": "Before each tool call, reason briefly in plain text: what you know so far and what you check next.",
    "thinking": "",  # the model reasons in its own trained thinking mode before every step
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


def system_prompt(split, instructions, rules_mode):
    """Shared by every question: the instructions, then the whole rulebook (--rules full) or nothing more
    (--rules retrieved: the model only sees the spotlight rows and what search_rules returns)."""
    text = pathlib.Path(instructions).read_text(encoding="utf8").rstrip()
    if rules_mode == "full":
        return text + "\n\nThe rulebook for this dataset follows. Its rules override your own assumptions.\n\n" + read_or(split / "rulebook.md")
    return text + "\n\nThe rulebook is not shown in full: search it with search_rules whenever a rule may apply."


def spotlight(q, index):
    """The rulebook rows that best match the question, quoted beside it (retrieved, not chosen by an LLM)."""
    ids = index.search(q["question"])
    return ("\n\nRulebook rows that may decide this question (retrieved by search; check that they apply):\n"
            + index.format(ids)) if ids else ""


def question_prompt(q, split, tables, tok, catalog_tokens):
    """Everything specific to one question. The catalog is cut to catalog_tokens tokens."""
    readme = read_or(split / "data" / q["business_id"] / "README.md")
    catalog = read_or(tables / q["business_id"] / "catalog.md", "(no catalog)")
    catalog = tokens.clip_tokens(tok, catalog, catalog_tokens)
    return (f"Today (as_of_date): {q['as_of_date']}\n\nREADME of this business:\n{readme}\n\n"
            f"{catalog}\n\nQuestion: {q['question']}")


def build_messages(q, split, tables, tok, args, index):
    """System (shared) + this question. Also returns the parts, for the token table."""
    system = system_prompt(split, args.instructions, args.rules)
    rows = spotlight(q, index) if args.spotlight else ""
    user = question_prompt(q, split, tables, tok, args.catalog_tokens) + rows
    if REASONING[args.reasoning]:
        user += "\n\n" + REASONING[args.reasoning]
    parts = {"system": system, "question": user}
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], parts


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


def run_session(q, split, tables, tok, tokenizer, model, index, args, temperature, seed, log_path):
    """One attempt: a fresh kernel (no variables left over from another attempt) and a fresh conversation."""
    messages, _ = build_messages(q, split, tables, tok, args, index)
    kernel = Kernel(tables / q["business_id"], q["as_of_date"], tok, args.tool_tokens, args.code_timeout)
    return agent.run_agent(messages, tokenizer, model, kernel, index, args, temperature, seed, final_json, log_path)


def solve(q, split, tables, tok, tokenizer, model, index, args, log_dir):
    """--votes 1: one agent session. --votes N: N sampled sessions, then a vote (as in lecture 2).

    The answer is kept only when at least --vote-k attempts agree and no other group is as large; otherwise abstain.
    """
    _, parts = build_messages(q, split, tables, tok, args, index)
    print(f"{q['id']}\n{tokens.budget_table(tok, parts, args.context_window)}", flush=True)
    log = lambda i: log_dir / f"q_{q['id']}_attempt{i}.json"  # the transcript, rewritten after every step
    if args.votes <= 1:
        attempt = run_session(q, split, tables, tok, tokenizer, model, index, args, args.temperature, args.seed, log(0))
        return {"final": attempt["pred"], "stage": attempt["stage"], "attempts": [attempt]}
    attempts = [run_session(q, split, tables, tok, tokenizer, model, index, args, args.vote_temperature, 1000 + i, log(i))
                for i in range(args.votes)]
    groups = vote_groups([a["pred"] for a in attempts])
    top = groups[0] if groups else []
    if len(top) >= args.vote_k and not (len(groups) > 1 and len(groups[1]) == len(top)):
        return {"final": top[0], "stage": f"vote {len(top)} of {args.votes}", "attempts": attempts}
    return {"final": {"type": "abstain"}, "stage": f"split {len(top)} of {args.votes}", "attempts": attempts}