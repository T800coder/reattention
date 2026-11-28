import os
import sys
from pathlib import Path

import pytest
import torch

from reattn_v2.rope_mix import head_bases, headwise_rope, rotate_half


def upstream_rope(q, k, base, position_ids=None):
    """Upstream LlamaRotaryEmbedding.forward + apply_rotary_pos_emb (re_attention_llama.py), copied."""
    d = q.shape[-1]
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d))
    if position_ids is None:
        position_ids = torch.arange(k.shape[2])[None, :].float()
    inv_freq_expanded = inv_freq[None, :, None].float().expand(k.shape[0], -1, 1)
    position_ids_expanded = position_ids[:, None, :].float()
    with torch.autocast(device_type="cpu", enabled=False):
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(k.dtype), emb.sin().to(k.dtype)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q_len = q.shape[2]
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def test_paper_bases():
    b = head_bases(32, 10000, 13000)
    assert b[0] == 10000 and b[16] == pytest.approx(11500) and b[31] == pytest.approx(13000 - 3000 / 32)


@pytest.mark.parametrize("q_len", [1, 7, 300])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_equal_bases_match_upstream(q_len, dtype):
    g = torch.Generator().manual_seed(q_len)
    q = torch.randn(1, 8, q_len, 64, generator=g).to(dtype)
    k = torch.randn(1, 8, 4096, 64, generator=g).to(dtype)
    a = upstream_rope(q, k, 10000.0)
    b = headwise_rope(q, k, None, 10000.0, 10000.0)
    torch.testing.assert_close(b[0], a[0], rtol=0, atol=2e-3 if dtype == torch.float16 else 1e-5)
    torch.testing.assert_close(b[1], a[1], rtol=0, atol=2e-3 if dtype == torch.float16 else 1e-5)


def test_mixture_changes_all_heads_but_the_first():
    q = torch.randn(1, 4, 5, 64)
    k = torch.randn(1, 4, 2000, 64)
    a = upstream_rope(q, k, 10000.0)
    b = headwise_rope(q, k, None, 10000.0, 13000.0)
    torch.testing.assert_close(b[1][:, 0], a[1][:, 0], rtol=0, atol=1e-5)
    assert not torch.allclose(b[1][:, 1:], a[1][:, 1:], atol=1e-3)


def test_gqa_query_heads_share_their_key_heads_base():
    q = torch.randn(1, 8, 3, 64)
    k = torch.randn(1, 2, 100, 64)
    qe, ke = headwise_rope(q, k, None, 10000.0, 13000.0)
    # query heads 4..7 use key head 1's base: compare with a per-head run at that base
    base1 = float(head_bases(2, 10000.0, 13000.0)[1])
    ref_q, _ = upstream_rope(q[:, 4:], k[:, 1:2].expand(-1, 4, -1, -1), base1)
    torch.testing.assert_close(qe[:, 4:], ref_q, rtol=0, atol=1e-4)
