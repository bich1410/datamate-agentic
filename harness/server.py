#!/usr/bin/env python3
"""Demo server: puts a web page (index.html) in front of the agent of this repo.

Put this file in the harness folder, next to predict.py, and run it from there:
  python server.py --data ../data/train --model <model folder> --port 8000

What it does:
- loads the model, the tables and the rulebook index ONCE (like predict.py does), then waits for questions
- POST /chat      {question, business_id, as_of_date}  -> {job_id}      (starts the agent)
- GET  /jobs/<id> -> {status, steps, result}            (the page polls it: steps appear while the agent works)
- GET  /meta      -> businesses and sample questions of the split
- GET  /health    -> {ready, busy, queued}

Threads: the Python kernel in tools.py stops runaway code with signal.alarm, and Python only allows signals in the
MAIN thread. So the agent runs in the main thread (one question at a time: there is one GPU), and the web server
(uvicorn) runs in a side thread.
"""
import argparse
import json
import pathlib
import queue
import threading
import time
import traceback
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import llm
import run_eval
import tokens
from preprocess import process_split
from rag import RuleIndex

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATE = {"ready": False, "busy": False, "split": None, "samples": [], "businesses": []}
JOBS = {}
WAITING = queue.Queue()  # jobs wait here until the main thread takes them


class ChatRequest(BaseModel):
    question: str
    business_id: str
    as_of_date: str


def first_line(path, limit=70):
    try:
        for line in path.read_text(encoding="utf8").splitlines():
            line = line.strip().lstrip("#").strip()
            if line:
                return line[:limit]
    except OSError:
        pass
    return ""


def read_steps(log_path):
    """The agent saves its transcript after every step (agent.save): read the steps made so far."""
    if not log_path or not log_path.exists():
        return []
    try:
        steps = json.loads(log_path.read_text(encoding="utf8"))["steps"]
    except (ValueError, KeyError, OSError):  # caught while it was being rewritten: the next poll gets it
        return None
    return [{"step": s["step"], "reasoning": (s.get("reasoning") or "")[:3000], "said": s.get("said", ""),
             "nudged": bool(s.get("nudged")),
             "calls": [{"name": c["name"], "arguments": c["arguments"], "permission": c.get("permission", ""),
                        "result": c.get("result", "")} for c in s.get("calls", [])]} for s in steps]


def newest_log(job):
    """With --votes > 1 there is one log per attempt: show the one written last."""
    logs = sorted(job["log_dir"].glob(f"q_{job['q']['id']}_attempt*.json"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


@app.get("/health")
def health():
    return {"ok": True, "ready": STATE["ready"], "busy": STATE["busy"], "queued": WAITING.qsize()}


@app.get("/meta")
def meta():
    return {"businesses": STATE["businesses"], "samples": STATE["samples"]}


@app.post("/chat")
def chat(req: ChatRequest):
    if not STATE["ready"]:
        raise HTTPException(503, "The model is still loading.")
    if req.business_id not in {b["id"] for b in STATE["businesses"]}:
        raise HTTPException(400, f"Unknown business_id {req.business_id!r}")
    job_id = uuid.uuid4().hex[:8]
    q = {"id": f"demo_{job_id}", "question": req.question.strip(), "business_id": req.business_id,
         "as_of_date": req.as_of_date}
    JOBS[job_id] = {"status": "queued", "q": q, "log_dir": STATE["logs"], "result": None, "error": "", "start": None}
    WAITING.put(job_id)
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def job(job_id: str):
    j = JOBS.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    steps = read_steps(newest_log(j))
    out = {"status": j["status"], "steps": steps if steps is not None else j.get("last_steps", []),
           "result": j["result"], "error": j["error"],
           "elapsed": round(time.time() - j["start"]) if j["start"] else 0, "queued": WAITING.qsize()}
    j["last_steps"] = out["steps"]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/train")
    parser.add_argument("--result", default="../result_demo")
    parser.add_argument("--model", required=True, help="Hugging Face repo id or local folder")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--instructions", default=str(run_eval.ROOT / "instructions.md"))
    parser.add_argument("--context-window", type=int, default=32768)
    parser.add_argument("--catalog-tokens", type=int, default=4000)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--reasoning", choices=sorted(run_eval.REASONING), default="thinking")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--tool-tokens", type=int, default=2000)
    parser.add_argument("--code-timeout", type=int, default=60)
    parser.add_argument("--compact-at", type=int, default=24000)
    parser.add_argument("--compaction", choices=["delete", "window", "summarize"], default="delete")
    parser.add_argument("--keep-turns", type=int, default=3)
    parser.add_argument("--rules", choices=["full", "retrieved"], default="full")
    parser.add_argument("--spotlight", type=int, default=1)
    parser.add_argument("--rag-k", type=int, default=5)
    parser.add_argument("--embedder", default="")
    parser.add_argument("--reranker", default="")
    parser.add_argument("--votes", type=int, default=1, help="1 = one attempt (fast, best for a live demo)")
    parser.add_argument("--vote-k", type=int, default=2)
    parser.add_argument("--vote-temperature", type=float, default=0.6)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    split, result = pathlib.Path(args.data).resolve(), pathlib.Path(args.result).resolve()
    logs, tables = result / "logs", result / "work" / "tables"
    logs.mkdir(parents=True, exist_ok=True)
    STATE["logs"] = logs

    # The web server starts first, so the page can show "model loading" instead of a connection error.
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    threading.Thread(target=uvicorn.Server(config).run, daemon=True).start()
    print(f"web server on port {args.port}; loading the model ...", flush=True)

    process_split(split, tables)
    index = RuleIndex(run_eval.read_or(split / "rulebook.md"), args.rag_k, args.embedder or None, args.reranker or None)
    tokenizer, model = llm.load_model(args.model)
    tok = tokens.load(args.model)
    print(llm.describe_model(model, args.context_window), flush=True)

    STATE["businesses"] = [{"id": d.name, "name": first_line(d / "README.md")}
                           for d in sorted((split / "data").iterdir()) if d.is_dir()]
    questions = run_eval.load_jsonl(split / "questions.jsonl") if (split / "questions.jsonl").exists() else []
    STATE["samples"] = [{"question": q["question"], "business_id": q["business_id"], "as_of_date": q["as_of_date"]}
                        for q in questions[:8]]
    STATE["ready"] = True
    print("READY: open index.html and ask a question.", flush=True)

    while True:  # the agent runs here, in the main thread
        job_id = WAITING.get()
        j = JOBS[job_id]
        j["status"], j["start"], STATE["busy"] = "running", time.time(), True
        try:
            session = run_eval.solve(j["q"], split, tables, tok, tokenizer, model, index, args, logs)
            j["result"] = {"final": session["final"], "stage": session["stage"]}
            j["status"] = "done"
        except Exception:
            j["error"], j["status"] = traceback.format_exc()[-1500:], "error"
            print(j["error"], flush=True)
        STATE["busy"] = False


if __name__ == "__main__":
    main()
