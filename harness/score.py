"""Answer format check. Scoring against reference answers is added in lecture 7 (evaluation)."""
import math
import re


def num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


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