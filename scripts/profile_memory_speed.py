"""Peak GPU memory, prefill time and decode speed for one (cache type, length) pair.

Runs one saved July NIAH prompt through the same wrapper and re_attn_config as the
July jobs, so the input is identical to a saved job. Run each pair in a fresh
process (the job script does this) so memory from one run never leaks into the next.

Measured per repeat:
  A. generate 32 new tokens (EOS suppressed so exactly 32 are produced):
     wall time, peak allocated and reserved memory, and whether the saved July
     prediction is a prefix of the output (a reproduction check)
  B. generate 1 new token: wall time, taken as prefill time
  decode tokens/s = 31 / (A - B); prefill tokens/s = input tokens / B

  Phase 5 additions: decode speed from per-step timestamps (a hook on lm_head records the
  time of every forward pass; decode tok/s = (n-1) / (time of last step - time of the step
  that produced the first new token)), so prefill variance no longer leaks into decode speed.
  Also the full output text, so two runs can be compared exactly.

Output: one JSON file. An out-of-memory error is recorded as such, never retried.

The INT8 cache module sets PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:24 when imported, but
PyTorch reads it only when CUDA starts. Job 422312 started CUDA first, so the setting never
applied and INT8 128K/200K ran out of memory. It is now set before torch is imported.
"""

from __future__ import annotations

import os
import sys

if "int8" in sys.argv:  # must happen before torch starts CUDA (see docstring)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:24")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

MODEL = "/home/rethinkingai-self/24b0400/models/Llama-2-7b-chat-hf"

# Identical to every July ReAttention eval config (findings section 2).
RE_ATTN_CONFIG = {
    "global_size": 32, "mid_size": 4, "span_size": 32,
    "local_size": 2048, "chunk_size": 256,
    "first_prefill": 4096, "recall_type": "qk",
    "pe_original": False, "q_cache_len": 0,
    "rope_scaling": None, "recall_option": "default",
    "unique_option": "group_unique",
    "key_compress_ratio": 1, "value_compress_ratio": 1,
    "recall_clip": 63,
}


def build(cache):
    if cache == "int8":
        from opencompass.models.re_attention_int8.re_attention_wrapper import ReAttentionCausalLMInt8 as Cls
        pkg = "re_attention_int8"
    elif cache == "16bit":
        from opencompass.models.re_attention.re_attention_wrapper import ReAttentionCausalLM as Cls
        pkg = "re_attention"
    else:
        raise ValueError(cache)
    lm = Cls(
        path=MODEL, model_type="llama", tokenizer_path=MODEL,
        tokenizer_kwargs=dict(padding_side="left", truncation_side="left", use_fast=False, trust_remote_code=True),
        model_kwargs=dict(device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True),
        re_attn_config=dict(RE_ATTN_CONFIG), prompt_format="{prompt}", batch_padding=False,
        chat_enable=False, attn_implementation="flash_attention_2",
    )
    import opencompass
    cache_file = os.path.join(os.path.dirname(opencompass.__file__), "models", pkg, "cache_utils_v0921.py")
    return lm, cache_file


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _lm_head(lm):
    m = getattr(lm.model, "lm_head", None)
    if m is None:
        for name, mod in lm.model.named_modules():
            if name.endswith("lm_head"):
                return mod
    return m


def timed(lm, prompt, n_new):
    lm.generation_config.min_new_tokens = n_new  # suppress EOS so exactly n_new tokens come out
    stamps = []
    head = _lm_head(lm)

    def hook(_m, _i, _o):
        torch.cuda.synchronize()
        stamps.append(time.perf_counter())

    h = head.register_forward_hook(hook) if head is not None else None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        text = lm.generate([prompt], max_out_len=n_new)[0]
        torch.cuda.synchronize()
    finally:
        if h is not None:
            h.remove()
    total = time.perf_counter() - t0
    step = None
    if n_new > 1 and len(stamps) >= n_new:
        # last n_new stamps: the step that produced the first new token, then n_new-1 decode steps
        span = stamps[-1] - stamps[-n_new]
        step = dict(first_token_s=stamps[-n_new] - t0, decode_tok_per_s_steps=(n_new - 1) / span if span > 0 else None,
                    lm_head_calls=len(stamps))
    return (total, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), text, step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", choices=["16bit", "int8"], required=True)
    ap.add_argument("--prompt-file", required=True, help="July NIAH predictions JSON")
    ap.add_argument("--index", default="0")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    row = json.load(open(args.prompt_file))[args.index]
    prompt, saved_pred = row["origin_prompt"], row["prediction"]
    rec = dict(cache=args.cache, prompt_file=args.prompt_file, index=args.index,
               prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
               gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))

    lm, cache_file = build(args.cache)
    rec["cache_file_sha256"] = sha256(cache_file)
    rec["model_dtype"] = str(next(lm.model.parameters()).dtype)
    rec["input_tokens"] = int(lm.tokenizer(prompt, return_tensors="pt").input_ids.shape[-1])
    rec["weights_allocated_bytes"] = torch.cuda.memory_allocated()
    rec["runs"] = []

    for r in range(args.repeats):
        run = {}
        try:
            n = args.new_tokens
            tA, peakA, resA, text, step = timed(lm, prompt, n)
            tB, _, _, _, _ = timed(lm, prompt, 1)
            run.update(new_tokens=n, total_s=tA, prefill_s=tB, peak_allocated_bytes=peakA, peak_reserved_bytes=resA,
                       prefill_tok_per_s=rec["input_tokens"] / tB,
                       decode_tok_per_s=(n - 1) / (tA - tB) if tA > tB else None,
                       step_timing=step, output_text=text,
                       reproduces_saved_prediction=text.startswith(saved_pred.strip()) or saved_pred.strip().startswith(text.strip()),
                       output_head=text[:120])
        except torch.cuda.OutOfMemoryError as e:
            run.update(oom=True, peak_allocated_bytes=torch.cuda.max_memory_allocated(), error=str(e)[:300])
            rec["runs"].append(run)
            break
        rec["runs"].append(run)
        print(json.dumps(run), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(rec, open(args.out, "w"), indent=1)
    print("written", args.out)


if __name__ == "__main__":
    main()
