#!/usr/bin/env python3
"""The agent's tools: their definitions (what the model is told) and their code (what the harness runs).

  python         a persistent Python kernel: the business's tables are already loaded as pandas DataFrames and
                 variables stay between calls (the original repo runs the same idea as a separate Jupyter kernel)
  search_rules   retrieval over the rulebook (rag.py): the rule rows that best match a query
  submit_answer  ends the session; the format is checked first, and a wrong format goes back to the model to fix

Every python call passes a permission check first (allow or deny, with a reason the model reads).
"""
import ast
import contextlib
import io
import json
import re
import signal
import traceback

import numpy as np
import pandas as pd

import tokens
from score import valid_format

TOOLS = [
    {"type": "function", "function": {
        "name": "python",
        "description": ("Run Python code in a persistent kernel. Every table of this business is a pandas DataFrame "
                        "with the name shown in the catalog (all values are raw text: convert with pd.to_numeric and "
                        "pd.to_datetime). pd, np and today (a pd.Timestamp) are ready. Variables stay between calls. "
                        "The value of the last line is printed. Print only aggregates and small samples."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Python code to run"}}, "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "search_rules",
        "description": "Search the dataset's rulebook; returns the rule rows that best match the query.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what you need a rule for, in Vietnamese"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "submit_answer",
        "description": ("Submit the final answer and end. type: number, percent, string, date, boolean, list, table, "
                        "unanswerable or abstain. answer: the value as JSON (48250000, -12.45, \"name\", \"2026-08-15\", "
                        "true, [\"a\", \"b\"], {\"columns\": [...], \"rows\": [[...]]}); leave it out for unanswerable "
                        "and abstain. reason: required for unanswerable."),
        "parameters": {"type": "object", "properties": {
            "type": {"type": "string"}, "answer": {"description": "the answer value, as JSON"},
            "reason": {"type": "string"}}, "required": ["type"]}}},
]

# Permission policy: (pattern, reason). The data is read-only and nothing outside the kernel is needed.
DENY = [
    (r"\bimport\s+(os|sys|subprocess|shutil|socket|requests|urllib|http)\b|\bfrom\s+(os|sys|subprocess|shutil|socket|requests|urllib|http)\b",
     "system, process and network modules are not available"),
    (r"\b(subprocess|shutil|os\.(system|remove|unlink|rmdir|popen))\b", "no shell or file deletion"),
    (r"\bopen\s*\([^)]*['\"][wax]\+?b?['\"]", "files may not be written"),
    (r"\b(__import__|exec|eval|compile)\s*\(", "no dynamic code"),
    (r"\b(exit|quit)\s*\(", "the kernel must keep running"),
]


def permission(code):
    """Allow or deny a proposed python call before it runs. A pattern list, not a real sandbox."""
    for pattern, reason in DENY:
        if re.search(pattern, code):
            return "deny", reason
    return "allow", ""


class Kernel:
    """A persistent namespace with the business's tables: every python call runs in it."""

    def __init__(self, tables_dir, today, tok, output_tokens=2000, timeout=60):
        self.namespace = {"pd": pd, "np": np, "today": pd.Timestamp(today)}
        for path in sorted(tables_dir.glob("*.parquet")):
            self.namespace[path.stem] = pd.read_parquet(path)
        self.tok, self.output_tokens, self.timeout = tok, output_tokens, timeout

    def run(self, code):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            try:
                self._execute(code)
            except Exception as error:  # the model sees the error and the line of its own code, not the harness
                frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == "<python>"]
                print((f"line {frames[-1].lineno}: " if frames else "") + f"{type(error).__name__}: {error}")
        output = buffer.getvalue().strip() or "(no output)"
        return tokens.clip_tokens(self.tok, output, self.output_tokens)  # long outputs would flood the context

    def _execute(self, code):
        tree = ast.parse(code)
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None

        def stop(*_):
            raise TimeoutError(f"stopped after {self.timeout}s")

        signal.signal(signal.SIGALRM, stop)  # a runaway loop must not freeze the whole run
        signal.alarm(self.timeout)
        try:
            exec(compile(tree, "<python>", "exec"), self.namespace)
            if last is not None:  # like a notebook: show the value of the last line
                value = eval(compile(ast.Expression(last.value), "<python>", "eval"), self.namespace)
                if value is not None:
                    print(value.to_string(max_rows=30) if isinstance(value, (pd.DataFrame, pd.Series)) else repr(value))
        finally:
            signal.alarm(0)


def parse_value(text):
    """A parameter arrives as text in the XML call format; JSON values (numbers, lists, ...) are decoded."""
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text.strip()


def submit(arguments):
    """(message for the model, final answer or None). A wrong format is returned as a message to fix."""
    kind = str(arguments.get("type", "")).strip()
    final = {"type": kind}
    if kind == "unanswerable":
        final["reason"] = str(arguments.get("reason") or "")
    elif kind != "abstain":
        answer = parse_value(arguments.get("answer"))
        final["answer"] = str(answer) if kind in ("string", "date") and answer is not None else answer
    if kind == "unanswerable" and not final["reason"].strip():
        return "Format problem: unanswerable needs a reason. Call submit_answer again.", None
    if not valid_format(final):
        return (f"Format problem: {json.dumps(final, ensure_ascii=False)} is not a valid {kind or 'answer'}. "
                "Fix it and call submit_answer again."), None
    return "Answer recorded.", final


def execute(call, kernel, rules):
    """Runs one tool call. Returns (text for the model, final answer or None, permission decision)."""
    name, arguments = call["name"], call["arguments"]
    if name == "python":
        code = str(arguments.get("code", ""))
        decision, reason = permission(code)
        if decision == "deny":
            return f"Denied: {reason}. Use pandas on the loaded tables.", None, decision
        return kernel.run(code), None, decision
    if name == "search_rules":
        return rules.format(rules.search(str(arguments.get("query", "")))), None, "allow"
    if name == "submit_answer":
        message, final = submit(arguments)
        return message, final, "allow"
    return f"Unknown tool {name!r}. Available: python, search_rules, submit_answer.", None, "deny"