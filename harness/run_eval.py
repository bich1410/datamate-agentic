#!/usr/bin/env python3
"""One question -> one model answer. Later lectures grow this file into full agent sessions."""
import json
import pathlib

import llm
import tokens

ROOT = pathlib.Path(__file__).resolve().parent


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


def run_session(q, split, tables, tok, tokenizer, model, args):
    """Prompt -> token budget check -> generation -> parsed answer."""
    system, user = system_prompt(split, args.instructions), question_prompt(q, split, tables, tok, args.catalog_tokens)
    parts = {"system": system, "question": user}
    print(f"{q['id']}\n{tokens.budget_table(tok, parts, args.context_window)}", flush=True)
    need = sum(tokens.count(tok, text) for text in parts.values()) + args.max_new_tokens + 64  # 64: chat-template tokens
    if need > args.context_window:
        return {"pred": None, "text": "", "info": {"skipped": f"needs {need} tokens, window is {args.context_window}"}}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text, info = llm.generate(tokenizer, model, messages, max_new_tokens=args.max_new_tokens,
                              temperature=args.temperature, seed=args.seed, enable_thinking=args.thinking)
    return {"pred": final_json(text), "text": text, "info": info}