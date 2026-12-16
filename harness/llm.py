#!/usr/bin/env python3
"""The model, seen the way lecture 1 describes it, and a hand-written generation loop.

Decoder-only LLM = token IDs -> embeddings (+ positions) -> stacked self-attention layers
-> one vector of size d_model per position -> linear layer to vocabulary size (logits)
-> softmax -> pick a token -> append it to the input -> repeat.

The original repo hands this loop to a serving engine (SGLang). Here it is written out, so every
step of the lecture-1 picture is visible in code.

Demo:  python llm.py --model Qwen/Qwen3-8B --text "Doanh thu hôm nay là"
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_id, dtype=torch.float16):
    """Tokenizer + model. fp16 because a T4 has no bf16; device_map="auto" splits layers over the GPUs."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    on_gpu = torch.cuda.is_available()
    dtype = dtype if on_gpu else torch.float32  # half precision is for the GPU; a CPU run uses fp32
    device_map = "auto" if on_gpu else None
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device_map)
    except TypeError:  # older transformers call the argument torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device_map)
    return tokenizer, model.eval()


def describe_model(model):
    """The numbers of the lecture-1 'Parameters' box, read from the real model."""
    config = getattr(model.config, "text_config", model.config)
    d_model, vocab = config.hidden_size, config.vocab_size
    total = sum(p.numel() for p in model.parameters())
    return (
        f"vocabulary size = {vocab}\n"
        f"d_model          = {d_model}   (length of one token vector)\n"
        f"layers           = {config.num_hidden_layers}\n"
        f"embedding table  = {vocab} x {d_model} = {vocab * d_model / 1e6:.0f}M parameters\n"
        f"all parameters   = {total / 1e9:.2f}B  (embedding table is {vocab * d_model / total:.1%} of them)"
    )


def stop_token_ids(model, tokenizer):
    ids = getattr(model.generation_config, "eos_token_id", None)
    if ids is None:
        ids = tokenizer.eos_token_id
    return set(ids if isinstance(ids, (list, tuple)) else [ids])


def to_logits(model, hidden):
    """Decoder output -> logits: the last position's vector (d_model) through the linear layer (vocab size)."""
    return model.get_output_embeddings()(hidden[:, -1])[0].float()


def pick(logits, temperature, rng):
    """Chooses the next token ID from logits.

    temperature 0: the most likely token (greedy), the same answer every time.
    temperature > 0: softmax(logits / temperature) is the probability of each token and one token is sampled
    from it. A low value sharpens the distribution, a high value flattens it. Repeated attempts at the same
    question differ only because of this sampling (the original repo samples at 0.6 for its voting attempts).
    """
    if temperature <= 0:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits / temperature, dim=-1)
    return int(torch.multinomial(probs.cpu(), 1, generator=rng))


@torch.no_grad()
def generate(tokenizer, model, messages, max_new_tokens=512, temperature=0.0, seed=0,
             enable_thinking=False, prefill_chunk=2048):
    """Chat messages -> (answer text, info). One loop iteration = one token.

    The model is run in two phases. Prefill: the whole prompt goes through at once. Decode: from then on
    only the newest token goes in; the earlier tokens' keys (K) and values (V) are kept in `past`
    instead of being recomputed (the "KV cache", covered properly in lecture 5).
    """
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    backbone, stops, rng = model.base_model, stop_token_ids(model, tokenizer), torch.Generator().manual_seed(seed)
    started, past = time.time(), None

    for start in range(0, ids.shape[1], prefill_chunk):  # chunks keep memory low on a 16 GB GPU
        out = backbone(input_ids=ids[:, start:start + prefill_chunk], past_key_values=past, use_cache=True)
        past = out.past_key_values

    new_tokens, stop = [], "length"
    while len(new_tokens) < max_new_tokens:
        token = pick(to_logits(model, out.last_hidden_state), temperature, rng)
        if token in stops:
            stop = "eos"
            break
        new_tokens.append(token)
        if len(new_tokens) == max_new_tokens:
            break
        out = backbone(input_ids=torch.tensor([[token]], device=ids.device), past_key_values=past, use_cache=True)
        past = out.past_key_values

    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text, {"prompt_tokens": ids.shape[1], "new_tokens": len(new_tokens), "stop": stop,
                  "seconds": round(time.time() - started, 1)}


@torch.no_grad()
def top_next_tokens(tokenizer, model, text, k=10):
    """The k most likely next tokens after `text`, with their softmax probabilities."""
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
    probs = torch.softmax(to_logits(model, hidden), dim=-1)
    best = probs.topk(k)
    shapes = f"hidden {tuple(hidden.shape)} -> last position {hidden.shape[-1]} numbers -> {probs.shape[0]} logits"
    return [(tokenizer.decode([int(i)]), float(p)) for p, i in zip(best.values, best.indices)], shapes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face repo id or local folder")
    parser.add_argument("--text", default="Doanh thu hôm nay là")
    options = parser.parse_args()
    tokenizer, model = load_model(options.model)
    print(describe_model(model))
    candidates, shapes = top_next_tokens(tokenizer, model, options.text)
    print(f"\nAfter {options.text!r}\n{shapes}")
    for piece, probability in candidates:
        print(f"  {probability:7.2%}  {piece!r}")
    messages = [{"role": "user", "content": "Doanh thu là gì? Trả lời trong một câu."}]
    for temperature in (0.0, 0.8):
        answer, info = generate(tokenizer, model, messages, max_new_tokens=60, temperature=temperature)
        print(f"\ntemperature {temperature}: {answer!r}\n  {info}")