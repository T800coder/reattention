"""Tests for the INT8 KV-cache patch.

The patched file lives only on Prajna. Copy it to
upstream_patched/cache_utils_int8.py (see RUNBOOK.md, step 3) and these tests run;
until then they are skipped, never silently passed.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

PATCHED = Path(__file__).resolve().parents[1] / "upstream_patched" / "cache_utils_int8.py"

pytestmark = pytest.mark.skipif(not PATCHED.exists(), reason="INT8 cache file not copied from Prajna yet")


@pytest.fixture(scope="module")
def cache_mod():
    # The module imports a Triton kernel relative to its package; stub it for CPU.
    pkg = types.ModuleType("re_attention_int8")
    pkg.__path__ = [str(PATCHED.parent)]
    sys.modules["re_attention_int8"] = pkg
    stub = types.ModuleType("re_attention_int8.einsum_topk_fuse20240907")
    stub.einsum_topk_func = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Triton kernel not available on CPU"))
    sys.modules[stub.__name__] = stub
    spec = importlib.util.spec_from_file_location("re_attention_int8.cache_utils_int8", PATCHED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_helpers_exist(cache_mod):
    assert hasattr(cache_mod.DynamicCache, "_quantize_kv")
    assert hasattr(cache_mod.DynamicCache, "_dequantize_kv")


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_round_trip_error_is_within_half_a_step(cache_mod, dtype):
    torch.manual_seed(0)
    x = (torch.randn(1, 32, 300, 128) * 3).to(dtype)
    q, scale = cache_mod.DynamicCache._quantize_kv(x)
    assert q.dtype == torch.int8
    assert scale.shape[-1] == 1
    y = cache_mod.DynamicCache._dequantize_kv(q, scale, dtype)
    assert y.dtype == dtype and y.shape == x.shape
    step = scale.float()
    err = (y.float() - x.float()).abs()
    # In float16 the divide and multiply each round, so allow one float16 rounding of
    # the value on top of half a step (changed 30 Nov 2026 with Ishitva's approval; the
    # July file gave max 0.576 step in fp16, exactly 0.500 step in fp32). fp32 stays exact.
    rounding = torch.finfo(dtype).eps * x.float().abs() if dtype == torch.float16 else 0.0
    assert torch.all(err <= step / 2 + 1e-3 * step + 1e-6 + rounding)


def test_quantized_bytes_are_half_of_fp16(cache_mod):
    x = torch.randn(1, 32, 1000, 128, dtype=torch.float16)
    q, scale = cache_mod.DynamicCache._quantize_kv(x)
    stored = q.numel() * q.element_size() + scale.numel() * scale.element_size()
    original = x.numel() * x.element_size()
    # int8 payload plus one 16-bit scale per token per head: 129/256 of fp16.
    assert stored / original == pytest.approx((128 + 2) / 256, rel=0.02)


def test_zero_rows_do_not_divide_by_zero(cache_mod):
    x = torch.zeros(1, 2, 4, 128)
    q, scale = cache_mod.DynamicCache._quantize_kv(x)
    y = cache_mod.DynamicCache._dequantize_kv(q, scale, torch.float32)
    assert torch.all(y == 0)
