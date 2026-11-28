"""Fix F3: head-wise RoPE base mixture (CoPMix, section 3.3), applied after ReAttention's selection.

CoPMix gives attention head i the base theta_i = (i / h) * (theta_max - theta_min) + theta_min,
with theta_min = 10000 and theta_max = 13000 by default. It is training-free.

Applied inside ReAttention it replaces the single-base RoPE that runs over the compacted
sequence [global | selected | local] (positions 0..L-1, pe_original=False). With
theta_min == theta_max == the model's base, the result equals upstream apply_rotary_pos_emb
(tested in tests/test_rope_mix.py).

Grouped-query attention: a key head's base is used by every query head in its group.
"""

from __future__ import annotations

import torch


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def head_bases(num_heads: int, theta_min: float, theta_max: float) -> torch.Tensor:
    i = torch.arange(num_heads, dtype=torch.float64)
    return (i / num_heads) * (theta_max - theta_min) + theta_min


def headwise_rope(q: torch.Tensor, k: torch.Tensor, position_ids, theta_min: float, theta_max: float):
    """q: (b, hq, q_len, d), k: (b, hk, k_len, d). Returns rotated (q, k) like upstream."""
    b, hq, q_len, d = q.shape
    hk, k_len = k.shape[1], k.shape[2]
    if hq % hk:
        raise ValueError("query heads must be a multiple of key heads")
    if position_ids is None:
        pos = torch.arange(k_len, device=k.device).float()[None, :]
    else:
        pos = position_ids.float().to(k.device)
    bases = head_bases(hk, theta_min, theta_max).to(torch.float32).to(k.device)              # (hk,)
    exponents = torch.arange(0, d, 2, dtype=torch.int64, device=k.device).float() / d         # (d/2,)
    inv_freq = 1.0 / (bases[:, None] ** exponents[None, :])                                   # (hk, d/2)
    with torch.autocast(device_type=k.device.type if k.device.type != "mps" else "cpu", enabled=False):
        freqs = pos[:, None, :, None].float() * inv_freq[None, :, None, :]                    # (b, hk, k_len, d/2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos_k, sin_k = emb.cos().to(k.dtype), emb.sin().to(k.dtype)
    group = hq // hk
    cos_q = cos_k.repeat_interleave(group, dim=1)[..., -q_len:, :].to(q.dtype)
    sin_q = sin_k.repeat_interleave(group, dim=1)[..., -q_len:, :].to(q.dtype)
    q_embed = q * cos_q + rotate_half(q) * sin_q
    k_embed = k * cos_k + rotate_half(k) * sin_k
    return q_embed, k_embed
