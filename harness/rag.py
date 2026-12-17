#!/usr/bin/env python3
"""Retrieval over the rulebook (RAG): find the rule rows that matter for a question and put them in the prompt.

Knowledge base: every rulebook table row, bullet or paragraph becomes one chunk, prefixed with its section
heading ("add context to chunks"); a row longer than `size` words is cut into windows that overlap.
Step 1, candidate retrieval: BM25 (keywords), optionally a dense embedding model (meaning), or both merged
(hybrid, by reciprocal rank fusion). Chunk embeddings are computed once; a query costs one small forward pass.
Step 2, ranking (optional): a cross-encoder reads query and chunk together and scores their relevance.
Retrieval quality: precision@k, recall@k, reciprocal rank and NDCG@k against hand-labelled queries.

  python rag.py --data ../data/train --list                       number every chunk (to label queries)
  python rag.py --data ../data/train --query "doanh thu theo ca"   show the top rows
  python rag.py --data ../data/train --eval labels.jsonl          lines: {"query": "...", "relevant": [3, 17]}
"""
import argparse
import json
import math
import pathlib
import re
import unicodedata
from collections import Counter

import torch


def fold(text):
    """Lowercase words without Vietnamese diacritics: casual questions are often typed without them."""
    text = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    return re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c)).lower())


def chunk_rulebook(rulebook, size=120, overlap=30):
    """[chunk text]: one per table row, bullet or paragraph line, with its section heading in front."""
    chunks, section, header = [], "", None
    for line in rulebook.splitlines():
        text = line.strip()
        if text.startswith("#"):
            section, header = text.lstrip("# ").strip(), None
            continue
        if not text or re.fullmatch(r"\|[\s:|-]+\|?", text):
            continue
        if text.startswith("|"):
            cells = [c.strip() for c in text.strip("|").split("|")]
            if header is None:  # the first row of a table names its columns
                header = cells
                continue
            text = "; ".join(f"{h}: {c}" for h, c in zip(header, cells) if c)
        else:
            header, text = None, re.sub(r"^[-*•]\s*", "", text)  # a bullet's marker carries no meaning
        words = text.split()
        for start in range(0, max(1, len(words) - overlap), size - overlap):
            chunks.append(f"[{section}] " + " ".join(words[start:start + size]))
    return chunks


class BM25:
    """Keyword relevance: rare words that the chunk repeats score high; long chunks are slightly penalised."""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.docs = [Counter(fold(c)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / max(1, len(self.docs))
        frequency = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in frequency.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        words = fold(query)
        result = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for w in words:
                tf = doc.get(w, 0)
                if tf:
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.average))
            result.append(s)
        return result


class Embedder:
    """Dense retrieval with an embedding model (for example BAAI/bge-m3): one vector per text, cosine similarity."""

    def __init__(self, model_id, chunks):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).eval()
        if torch.cuda.is_available():
            self.model = self.model.half().cuda()
        self.matrix = self.encode(chunks)  # precomputed once: the cheap part of dense retrieval

    @torch.no_grad()
    def encode(self, texts, batch=32):
        vectors = []
        for i in range(0, len(texts), batch):
            inputs = self.tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=512,
                                    return_tensors="pt").to(self.model.device)
            cls = self.model(**inputs).last_hidden_state[:, 0].float()  # the CLS position's vector
            vectors.append(torch.nn.functional.normalize(cls, dim=-1).cpu())
        return torch.cat(vectors)

    def scores(self, query):
        return (self.matrix @ self.encode([query])[0]).tolist()


class Reranker:
    """Step 2: a cross-encoder (for example BAAI/bge-reranker-v2-m3) reads query and chunk together."""

    def __init__(self, model_id):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        if torch.cuda.is_available():
            self.model = self.model.half().cuda()

    @torch.no_grad()
    def scores(self, query, texts):
        inputs = self.tokenizer([query] * len(texts), texts, padding=True, truncation=True, max_length=512,
                                return_tensors="pt").to(self.model.device)
        return self.model(**inputs).logits[:, 0].float().tolist()  # one relevance score per (query, chunk) pair


def ranking(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


class RuleIndex:
    def __init__(self, rulebook, k=5, embedder=None, reranker=None, size=120, overlap=30):
        self.chunks = chunk_rulebook(rulebook, size, overlap)
        self.k, self.bm25 = k, BM25(self.chunks)
        self.dense = Embedder(embedder, self.chunks) if embedder else None
        self.reranker = Reranker(reranker) if reranker else None

    def candidates(self, query, mode="hybrid"):
        """Chunk ids, best first. hybrid = reciprocal rank fusion: each list adds 1 / (60 + rank)."""
        lists = []
        if mode in ("bm25", "hybrid") or not self.dense:
            lists.append(ranking(self.bm25.scores(query)))
        if self.dense and mode in ("dense", "hybrid"):
            lists.append(ranking(self.dense.scores(query)))
        fused = Counter()
        for ranked in lists:
            for rank, i in enumerate(ranked):
                fused[i] += 1 / (60 + rank)
        return [i for i, _ in fused.most_common()]

    def search(self, query, mode="hybrid", rerank=True):
        ids = self.candidates(query, mode)
        if self.reranker and rerank:
            pool = ids[:max(20, self.k)]
            scores = self.reranker.scores(query, [self.chunks[i] for i in pool])
            ids = [pool[i] for i in ranking(scores)]
        return ids[:self.k]

    def format(self, ids):
        return "\n".join(f"({i}) {self.chunks[i]}" for i in ids) or "(no matching rule)"


def metrics(ranked, relevant, k):
    """Precision@k, recall@k, reciprocal rank and NDCG@k for one query (binary relevance)."""
    top, relevant = ranked[:k], set(relevant)
    hits = [1 if i in relevant else 0 for i in top]
    first = next((r for r, h in enumerate(hits, 1) if h), None)
    dcg = sum(h / math.log2(r + 1) for r, h in enumerate(hits, 1))
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(k, len(relevant)) + 1))
    return {"precision": sum(hits) / k, "recall": sum(hits) / max(1, len(relevant)),
            "RR": 1 / first if first else 0.0, "NDCG": dcg / ideal if ideal else 0.0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/train")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--embedder", default="", help="dense model, e.g. BAAI/bge-m3 (default: BM25 only)")
    parser.add_argument("--reranker", default="", help="cross-encoder, e.g. BAAI/bge-reranker-v2-m3")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--query", default="")
    parser.add_argument("--eval", default="", help="jsonl of {query, relevant chunk ids}")
    options = parser.parse_args()
    index = RuleIndex((pathlib.Path(options.data) / "rulebook.md").read_text(encoding="utf8"), options.k,
                      options.embedder or None, options.reranker or None)
    print(f"{len(index.chunks)} chunks")
    if options.list:
        print(index.format(range(len(index.chunks))))
    if options.query:
        print(index.format(index.search(options.query)))
    if options.eval:
        labels = [json.loads(line) for line in open(options.eval, encoding="utf8") if line.strip()]
        setups = [("bm25", "bm25", False)] + ([("dense", "dense", False), ("hybrid", "hybrid", False)] if index.dense else [])
        setups += [("hybrid + rerank" if index.dense else "bm25 + rerank", "hybrid", True)] if index.reranker else []
        for name, mode, rerank in setups:
            rows = [metrics(index.search(l["query"], mode, rerank) if rerank else index.candidates(l["query"], mode),
                            l["relevant"], options.k) for l in labels]
            print(f"{name:<16} " + "  ".join(f"{m}@{options.k} {sum(r[m] for r in rows) / len(rows):.3f}" for m in rows[0]))