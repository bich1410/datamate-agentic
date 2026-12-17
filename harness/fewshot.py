#!/usr/bin/env python3
"""Few-shot examples: in-context learning from solved questions of the train split.

No weight is updated. k solved (question -> answer) pairs are placed in the prompt as earlier chat turns,
and the model picks up the answer format and the choice of answer type from them, by attention over the
prompt. Examples never come from the business being asked about, so no example contains the answer.
"""
import json
import random
from collections import defaultdict

import run_eval


def load_examples(split):
    """[(question, reference answer)] of a split that has answers.jsonl; [] otherwise."""
    path = split / "answers.jsonl"
    if not path.exists():
        return []
    refs = {r["id"]: r for r in run_eval.load_jsonl(path)}
    return [(q, refs[q["id"]]) for q in run_eval.load_jsonl(split / "questions.jsonl") if q["id"] in refs]


def pick(examples, q, k, seed=0):
    """k examples from other businesses, taking one answer type after another so the types vary."""
    by_type = defaultdict(list)
    for example in examples:
        if example[0]["business_id"] != q["business_id"]:
            by_type[example[1]["type"]].append(example)
    rng = random.Random(f"{seed}-{q['id']}")  # the same question always gets the same examples
    for items in by_type.values():
        rng.shuffle(items)
    picked = []
    while len(picked) < k and any(by_type.values()):
        for kind in sorted(by_type):
            if by_type[kind] and len(picked) < k:
                picked.append(by_type[kind].pop())
    return picked


def answer_line(ref):
    """A reference answer written as the one JSON line the model must produce."""
    if ref["type"] == "unanswerable":
        return json.dumps({"type": "unanswerable", "reason": ref.get("reason") or "the data cannot answer this"}, ensure_ascii=False)
    return json.dumps({"type": ref["type"], "answer": ref["answer"]}, ensure_ascii=False)


def messages(picked):
    """Each example becomes a user turn (date + question) followed by an assistant turn (the answer line)."""
    turns = []
    for q, ref in picked:
        turns.append({"role": "user", "content": f"Today (as_of_date): {q['as_of_date']}\n\nQuestion: {q['question']}"})
        turns.append({"role": "assistant", "content": answer_line(ref)})
    return turns