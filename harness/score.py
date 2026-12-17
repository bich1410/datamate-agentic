"""Answers: format check, comparison, score. Same rules as the original repo's score.py.

is_correct is used twice: by self-consistency, to find which sampled attempts give the same answer, and
by the evaluation against the reference answers of the train split.
"""
import math
import re
import unicodedata


def norm(value):
    """Lowercase, NFC, punctuation to spaces: 'STING-dâu 330ml' and 'sting dâu 330ml' are equal."""
    text = unicodedata.normalize("NFC", str(value)).lower()
    text = "".join(c if c.isalnum() or c.isspace() else " " for c in text)
    return " ".join(text.split())


def num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def num_eq(a, b):
    a, b = num(a), num(b)
    return a is not None and b is not None and abs(a - b) < 1e-6


def str_eq(answer, forms):
    return isinstance(answer, str) and norm(answer) in {norm(f) for f in forms}


def cell_eq(answer, gold, aliases=()):
    return num_eq(answer, gold) if num(gold) is not None else str_eq(answer, [gold, *aliases])


def table_eq(answer, gold, aliases):
    """Same rows in any order; columns may come in another order when their names match."""
    if not isinstance(answer, dict) or not {"columns", "rows"} <= set(answer):
        return False
    wanted, got = [norm(c) for c in gold["columns"]], [norm(c) for c in answer["columns"]]
    if len(got) != len(wanted) or len(answer["rows"]) != len(gold["rows"]):
        return False
    order = [got.index(c) for c in wanted] if sorted(got) == sorted(wanted) else range(len(wanted))
    remaining = list(gold["rows"])
    for row in answer["rows"]:
        if len(row) != len(wanted):
            return False
        ordered = [row[i] for i in order]
        match = next((r for r in remaining if all(cell_eq(a, b, aliases) for a, b in zip(ordered, r))), None)
        if match is None:
            return False
        remaining.remove(match)
    return True


def is_correct(pred, gold):
    """True when pred would be scored as the same answer as gold."""
    kind = gold["type"]
    if pred.get("type") != kind:
        return False
    if kind == "unanswerable":
        return True
    answer, expected, aliases = pred.get("answer"), gold["answer"], gold.get("alias") or []
    if kind == "number":
        return num_eq(answer, expected)
    if kind == "percent":
        return num(answer) is not None and round(answer, 2) == round(expected, 2)
    if kind == "string":
        return str_eq(answer, [expected, *aliases])
    if kind in ("date", "boolean"):
        return answer == expected and type(answer) is type(expected)
    if kind == "list":
        return (isinstance(answer, list) and len(answer) == len(expected)
                and all(cell_eq(a, g, aliases) for a, g in zip(answer, expected)))
    if kind == "table":
        return table_eq(answer, expected, aliases)
    return False


def valid_format(pred):
    """Strict per-type format; a bad format is scored as wrong, so it is submitted as abstain instead."""
    kind, answer = pred.get("type"), pred.get("answer")
    if kind in ("number", "percent"):
        return num(answer) is not None
    if kind == "string":
        return isinstance(answer, str) and bool(answer.strip())
    if kind == "date":
        return isinstance(answer, str) and re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", answer) is not None
    if kind == "boolean":
        return isinstance(answer, bool)
    if kind == "list":
        return isinstance(answer, list) and all(isinstance(x, str) or num(x) is not None for x in answer)
    if kind == "table":
        return (isinstance(answer, dict) and isinstance(answer.get("columns"), list)
                and isinstance(answer.get("rows"), list)
                and all(isinstance(r, list) and len(r) == len(answer["columns"]) for r in answer["rows"]))
    return kind in ("unanswerable", "abstain")


def score(pred, gold):
    """+1 correct, 0 abstain or missing, -1 wrong."""
    if pred is None or pred.get("type") in (None, "abstain"):
        return 0
    return 1 if is_correct(pred, gold) else -1


if __name__ == "__main__":
    gold = {"type": "string", "answer": "Sting dâu 330ml", "alias": ["SP0042"]}
    assert score({"type": "string", "answer": "STING-dâu 330ml"}, gold) == 1
    assert score({"type": "string", "answer": "sp0042"}, gold) == 1
    assert score({"type": "string", "answer": "Sting dầu 330ml"}, gold) == -1
    assert score({"type": "abstain"}, gold) == 0 and score(None, gold) == 0
    assert score({"type": "percent", "answer": -12.449}, {"type": "percent", "answer": -12.45}) == 1
    assert score({"type": "list", "answer": ["b", "a"]}, {"type": "list", "answer": ["a", "b"]}) == -1
    table = {"type": "table", "answer": {"columns": ["kh", "no"], "rows": [["An", 1], ["Binh", 2]]}}
    assert score({"type": "table", "answer": {"columns": ["no", "kh"], "rows": [[2, "binh"], [1, "AN"]]}}, table) == 1
    assert score({"type": "unanswerable"}, {"type": "unanswerable", "answer": None}) == 1
    assert not valid_format({"type": "date", "answer": "15/08/2026"})
    print("score.py self-test ok")