"""CPU check of the profiler's per-step decode timing (Phase 5). CUDA calls are stubbed."""
import importlib.util
import sys
import time
from pathlib import Path

import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "profile_memory_speed.py"


def _load(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--cache", "16bit"])
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 1)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 2)
    spec = importlib.util.spec_from_file_location("pms", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class FakeLM:
    """3 prefill forwards (chunks), slow; then one fast forward per extra token."""
    def __init__(self):
        self.model = torch.nn.Module()
        self.model.lm_head = torch.nn.Linear(2, 2)
        self.generation_config = type("G", (), {})()

    def generate(self, prompts, max_out_len):
        x = torch.zeros(1, 2)
        for _ in range(3):
            time.sleep(0.05)
            self.model.lm_head(x)
        for _ in range(max_out_len - 1):
            time.sleep(0.01)
            self.model.lm_head(x)
        return ["out"]


def test_decode_rate_excludes_prefill(monkeypatch):
    m = _load(monkeypatch)
    total, _, _, text, step = m.timed(FakeLM(), "p", 11)
    assert text == "out" and step["lm_head_calls"] == 13
    # 10 decode steps of ~10 ms each: about 100 tok/s, far from the prefill-polluted rate
    assert 50 < step["decode_tok_per_s_steps"] < 110
    assert step["first_token_s"] >= 0.15


def test_int8_sets_alloc_conf_before_torch(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(sys, "argv", ["x", "--cache", "int8"])
    spec = importlib.util.spec_from_file_location("pms8", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import os
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:24"
