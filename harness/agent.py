#!/usr/bin/env python3
"""The agent loop (ReAct): the model reasons, calls a tool, reads the result, and repeats until it submits.

  observe -> plan -> act:   generate (reasoning + tool calls) -> permission + execute -> tool results -> generate ...

What the harness adds around the model:
- a budget of steps (--max-steps); when it runs out the attempt abstains
- a nudge when the model stops without calling a tool
- compaction when the conversation grows past --compact-at tokens: delete old tool outputs, keep a sliding
  window of recent steps, or have the model summarise the old steps
- the transcript is saved after every step (state and persistence: a crash keeps everything so far)
"""
import json
import re

import llm
import tools

CALL_XML = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.S)  # Qwen3.5 / Ornith format
PARAMETER = re.compile(r"<parameter=([\w.-]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.S)
CALL_JSON = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.S)  # Qwen3 (hermes) format

NUDGE = ("You stopped without calling a tool. Continue the work with the python tool, "
         "or call submit_answer if you have the answer.")
NUDGE_LONG = "Your step ran out of tokens before a tool call. Think less: make one tool call now."
REMOVED = "[output removed to save context; run the code again if you need it]"


def split_reasoning(text, thinking=False):
    """(reasoning, rest). With thinking on, the model's text is: reasoning </think> answer and tool calls.
    Thinking that was cut off by the token limit has no </think>: all of it is reasoning."""
    if "</think>" in text:
        reasoning, rest = text.split("</think>", 1)
        return reasoning.replace("<think>", "").strip(), rest.strip()
    return (text.strip(), "") if thinking else ("", text.strip())


def parse_tool_calls(content):
    """(text said before the calls, [{"name", "arguments"}]). An unclosed last call (cut off) is still read."""
    calls = []
    for name, body in CALL_XML.findall(content):
        calls.append({"name": name, "arguments": {key: value.strip("\n") for key, value in PARAMETER.findall(body)}})
    if not calls:
        for raw in CALL_JSON.findall(content):
            try:
                call = json.loads(raw)
                calls.append({"name": call["name"], "arguments": call.get("arguments") or {}})
            except (ValueError, KeyError, TypeError):
                continue
    cut = min([i for i in (content.find("<tool_call>"), content.find("<function=")) if i >= 0], default=len(content))
    return content[:cut].strip(), calls


def prompt_tokens(tokenizer, messages, enable_thinking):
    prompt = tokenizer.apply_chat_template(messages, tools=tools.TOOLS, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=enable_thinking)
    return len(tokenizer(prompt, add_special_tokens=False).input_ids)


def turns(history):
    """Groups the messages after the question into steps: one assistant message + the results that follow."""
    groups = []
    for message in history:
        if message["role"] == "assistant" or not groups:
            groups.append([])
        groups[-1].append(message)
    return groups


def summarize(tokenizer, model, old):
    """Summarization: one extra model call (no tools, no thinking) turns old steps into a few facts."""
    lines = []
    for message in old:
        for call in message.get("tool_calls", []):
            lines.append(f"CALL {call['function']['name']}: {json.dumps(call['function']['arguments'], ensure_ascii=False)}")
        if message.get("content"):
            lines.append(f"{message['role'].upper()}: {message['content']}")
    request = [{"role": "user", "content": "Summarize this work log of a data analysis in at most 10 short bullet "
                "points: tables and columns found, filters used, numbers computed, problems seen. Keep exact values.\n\n"
                + "\n".join(lines)[-20000:]}]
    text, _ = llm.generate(tokenizer, model, request, max_new_tokens=400)
    return split_reasoning(text)[1]


def compact(messages, tokenizer, model, args, enable_thinking):
    """Shrinks the conversation once it is longer than --compact-at tokens. The system prompt, the question and
    the last --keep-turns steps are always kept. Returns (messages, note or "")."""
    size = prompt_tokens(tokenizer, messages, enable_thinking)
    groups = turns(messages[2:])
    if size <= args.compact_at or len(groups) <= args.keep_turns:
        return messages, ""
    old, recent = groups[:-args.keep_turns], groups[-args.keep_turns:]
    if args.compaction == "delete":  # keep what was run, drop what it printed and the old reasoning
        kept = []
        for group in old:
            for message in group:
                message = {k: v for k, v in message.items() if k != "reasoning_content"}
                if message["role"] == "tool":
                    message["content"] = REMOVED
                kept.append(message)
        middle = kept
    elif args.compaction == "window":  # sliding window: the old steps disappear entirely
        middle = [{"role": "user", "content": f"({len(old)} earlier steps were removed to save context.)"}]
    else:  # summarize
        summary = summarize(tokenizer, model, [m for group in old for m in group])
        middle = [{"role": "user", "content": f"Summary of your earlier steps:\n{summary}\n\nContinue the work."}]
    messages = messages[:2] + middle + [m for group in recent for m in group]
    after = prompt_tokens(tokenizer, messages, enable_thinking)
    return messages, f"{args.compaction}: {size} -> {after} tokens"


def save(path, messages, steps):
    if path:
        path.write_text(json.dumps({"steps": steps, "messages": messages}, ensure_ascii=False, indent=1), encoding="utf8")


def run_agent(messages, tokenizer, model, kernel, rules, args, temperature, seed, fallback, log_path=None):
    """One attempt. messages = [system, question]. Returns {"pred", "stage", "steps"}."""
    thinking = args.reasoning == "thinking"
    steps, final, stage = [], None, f"out of steps ({args.max_steps})"
    for step in range(1, args.max_steps + 1):
        note = ""
        if args.compact_at:
            messages, note = compact(messages, tokenizer, model, args, thinking)
        if prompt_tokens(tokenizer, messages, thinking) + args.max_new_tokens > args.context_window:
            stage = "context window full"
            break
        text, info = llm.generate(tokenizer, model, messages, max_new_tokens=args.max_new_tokens,
                                  temperature=temperature, seed=seed * 100 + step, enable_thinking=thinking,
                                  tools=tools.TOOLS)
        reasoning, content = split_reasoning(text, thinking)
        said, calls = parse_tool_calls(content)
        assistant = {"role": "assistant", "content": said}
        if reasoning:
            assistant["reasoning_content"] = reasoning
        if calls:
            assistant["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                       for c in calls]
        messages.append(assistant)
        record = {"step": step, "reasoning": reasoning, "said": said, "calls": [], "compaction": note, **info}
        steps.append(record)

        if not calls:  # the model answered in text: accept a valid JSON answer, otherwise push it back to work
            pred = fallback(content)
            final = tools.submit(pred)[1] if isinstance(pred, dict) else None
            if final:
                stage = f"answered in text at step {step}"
                break
            messages.append({"role": "user", "content": NUDGE_LONG if info.get("stop") == "length" else NUDGE})
            record["nudged"] = True
            save(log_path, messages, steps)
            continue

        for call in calls:  # act, then observe
            result, submitted, decision = tools.execute(call, kernel, rules)
            messages.append({"role": "tool", "name": call["name"], "content": result})
            record["calls"].append({**call, "permission": decision, "result": result})
            print(f"  step {step}: {call['name']} [{decision}] -> {result[:80]!r}", flush=True)
            if submitted:
                final = submitted
                break
        save(log_path, messages, steps)
        if final:
            stage = f"submitted at step {step}"
            break
    save(log_path, messages, steps)
    return {"pred": final or {"type": "abstain"}, "stage": stage, "steps": steps}