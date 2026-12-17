#!/usr/bin/env python3
"""The model, seen the way lectures 1 and 2 describe it, and a hand-written generation loop.
Lecture 6: the loop also hands the tool definitions to the chat template, for the agent.

Decoder-only LLM = token IDs -> embeddings (+ positions) -> stacked self-attention layers
-> one vector of size d_model per position -> linear layer to vocabulary size (logits)
-> softmax -> pick a token -> append it to the input -> repeat.

The original repo hands this loop to a serving engine (SGLang). Here it is written out, so every
step of the lecture-1 picture is visible in code.

Demo:  python llm.py --model Qwen/Qwen3-8B --text "Doanh thu hôm nay là" --loss "hnay dthu bn" "hôm nay doanh thu bao nhiêu"
"""
import argparse
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


def load_model(model_id, dtype=torch.float16):
    """Tokenizer + model. fp16 because a T4 has no bf16; device_map="auto" splits layers over the GPUs.

    A quantized checkpoint of a multimodal model (such as an AWQ int4 Ornith) is loaded with its own class:
    its list of layers left unquantized uses that class's layer names. One short forward pass then unpacks
    the 4-bit weights, which happens only when the whole model is called, never when the backbone alone is.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    on_gpu = torch.cuda.is_available()
    dtype = dtype if on_gpu else torch.float32  # half precision is for the GPU; a CPU run uses fp32
    device_map = "auto" if on_gpu else None
    config = AutoConfig.from_pretrained(model_id)
    multimodal = (getattr(config, "architectures", None) or [""])[0].endswith("ForConditionalGeneration")
    loader = AutoModelForImageTextToText if multimodal and hasattr(config, "quantization_config") else AutoModelForCausalLM
    try:
        model = loader.from_pretrained(model_id, dtype=dtype, device_map=device_map)
    except TypeError:  # older transformers call the argument torch_dtype
        model = loader.from_pretrained(model_id, torch_dtype=dtype, device_map=device_map)
    model.eval()
    with torch.no_grad():
        model(input_ids=torch.tensor([[tokenizer.eos_token_id or 0]], device=model.device))
    return tokenizer, model


def attention_layers(config):
    """(full-attention layers, linear-attention layers). Hybrid models such as Ornith mix both kinds."""
    kinds = getattr(config, "layer_types", None) or ["full_attention"] * config.num_hidden_layers
    return kinds.count("full_attention"), len(kinds) - kinds.count("full_attention")


def kv_cache_bytes_per_token(model):
    """Bytes the KV cache keeps for one token: K and V, in every full-attention layer, for every key/value head.

    Linear-attention layers keep one fixed-size state instead, whatever the length.
    """
    config = getattr(model.config, "text_config", model.config)
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
    return 2 * attention_layers(config)[0] * kv_heads * head_dim * 2  # 2 bytes per number in fp16


def describe_model(model, context_window=16384):
    """The numbers of lectures 1 and 2, read from the real model's config."""
    config = getattr(model.config, "text_config", model.config)
    d_model, vocab, layers = config.hidden_size, config.vocab_size, config.num_hidden_layers
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    sharing = "MHA" if kv_heads == heads else "MQA" if kv_heads == 1 else f"GQA: {heads // kv_heads} query heads share one K/V head"
    theta = getattr(config, "rope_theta", None) or (getattr(config, "rope_parameters", None) or {}).get("rope_theta")
    experts = getattr(config, "num_experts", None) or getattr(config, "num_local_experts", None)
    total = sum(p.numel() for p in model.parameters())
    kv = kv_cache_bytes_per_token(model)
    return "\n".join([
        f"vocabulary size  = {vocab}",
        f"d_model          = {d_model}   (length of one token vector)",
        f"decoder layers   = {layers}: {attention_layers(config)[0]} full attention, {attention_layers(config)[1]} linear attention",
        f"embedding table  = {vocab} x {d_model} = {vocab * d_model / 1e6:.0f}M parameters ({vocab * d_model / total:.1%} of all)",
        f"all parameters   = {total / 1e9:.2f}B",
        f"attention heads  = {heads} query, {kv_heads} key/value ({sharing})",
        "positions        = " + (f"RoPE inside attention (theta {theta:g})" if theta else "not RoPE"),
        "normalization    = " + ("RMSNorm" if hasattr(config, "rms_norm_eps") else "other (see the model code)"),
        f"FFN              = {d_model} -> {getattr(config, 'intermediate_size', '?')} -> {d_model}",
        "experts (MoE)    = " + (f"{experts}, {getattr(config, 'num_experts_per_tok', '?')} used per token" if experts else "none (dense FFN)"),
        f"KV cache         = {kv / 1024:.0f} KB per token, {kv * context_window / 1e9:.2f} GB for {context_window} tokens",
        f"Chinchilla       = 20 tokens x {total / 1e9:.2f}B parameters = {20 * total / 1e12:.2f}T training tokens",
    ])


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
             enable_thinking=False, prefill_chunk=2048, tools=None):
    """Chat messages (+ tool definitions) -> (answer text, info). One loop iteration = one token.

    With tools, the chat template writes their definitions and the expected call format into the system turn;
    the model then answers with text that may contain tool calls, which agent.py reads.

    The model is run in two phases. Prefill: the whole prompt goes through at once. Decode: from then on
    only the newest token goes in; the earlier tokens' keys (K) and values (V) are kept in `past`
    instead of being recomputed (the "KV cache", covered properly in lecture 5).
    """
    prompt = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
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
def sequence_loss(tokenizer, model, text):
    """The training objective, measured on one text: every position predicts its next token at once.

    Returns (mean cross-entropy, perplexity = exp(loss)). Lower means the text is easier to predict.
    """
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state  # (1, n, d_model)
    logits = model.get_output_embeddings()(hidden[0, :-1]).float()  # position i predicts token i + 1
    loss = torch.nn.functional.cross_entropy(logits, ids[0, 1:].to(logits.device))
    return float(loss), float(torch.exp(loss))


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
    parser.add_argument("--loss", nargs="*", default=[], help="texts to score with the next-token loss")
    options = parser.parse_args()
    tokenizer, model = load_model(options.model)
    print(describe_model(model))
    for text in options.loss:
        loss, perplexity = sequence_loss(tokenizer, model, text)
        print(f"loss {loss:.2f}  perplexity {perplexity:8.1f}  {text!r}")
    candidates, shapes = top_next_tokens(tokenizer, model, options.text)
    print(f"\nAfter {options.text!r}\n{shapes}")
    for piece, probability in candidates:
        print(f"  {probability:7.2%}  {piece!r}")
    messages = [{"role": "user", "content": "Doanh thu là gì? Trả lời trong một câu."}]
    for temperature in (0.0, 0.8):
        answer, info = generate(tokenizer, model, messages, max_new_tokens=60, temperature=temperature)
        print(f"\ntemperature {temperature}: {answer!r}\n  {info}")