"""Check span_order against the real upstream ReAttention file.

Set UPSTREAM_REATTENTION to a folder holding upstream cache_utils_v0921.py
(OpenMOSS/ReAttention, re_attention/). Skipped when unset. The upstream file
is MIT-licensed but is not copied into this repo.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import torch

from reattn_v2.span_order import ordered_fetch_ids

ROOT = os.environ.get("UPSTREAM_REATTENTION")
pytestmark = pytest.mark.skipif(not ROOT, reason="UPSTREAM_REATTENTION not set")


@pytest.fixture(scope="module")
def upstream():
    pkg = types.ModuleType("re_attention_upstream")
    pkg.__path__ = [ROOT]
    sys.modules[pkg.__name__] = pkg
    stub = types.ModuleType("re_attention_upstream.einsum_topk_fuse20240907")
    stub.einsum_topk_func = None
    sys.modules[stub.__name__] = stub
    spec = importlib.util.spec_from_file_location(
        "re_attention_upstream.cache_utils_v0921", Path(ROOT) / "cache_utils_v0921.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("seed", range(10))
def test_position_mode_matches_upstream_method(upstream, seed):
    cfg = upstream.ReAttentionConfig(num_key_value_heads=32, num_attention_heads=32,
                                     global_size=32, span_size=32, local_size=2048)
    fake = types.SimpleNamespace(cache_config=cfg, _seen_tokens=64_000)
    g = torch.Generator().manual_seed(seed)
    idx = torch.unique(torch.randint(0, 64_000 - 32 - 2048, (63,), generator=g))
    counts = torch.ones_like(idx)
    for local in (2048, 1921, 2047):  # code shrinks local_size for 128-alignment
        want = upstream.DynamicCache.recall_operation_for_full(fake, idx, local)
        got = ordered_fetch_ids(idx, counts, 32, 64_000, 32, local, order="position")
        assert torch.equal(want, got)
