"""Fix F1: relevance-ordered layout of selected spans.

Upstream ReAttention (cache_utils_v0921.py, recall_operation_for_full) puts the
selected spans back in document order. With pe_original=False, RoPE positions
are then assigned 0..L-1 over [global | selected spans | local], so a span's
position inside the compacted scope follows its position in the document.

Measured on 6 probed trials at 64K (findings section 8.2): the needle is always
selected, failing needles sit at 29.9% to 44.5% of the compacted scope, and
needles at the edges of the scope (depth 0 and 100) score 100.

F1 moves the most-voted spans to the end of the selected block, right before
the local window and the question. Tokens inside a span keep their order.

order="position" reproduces upstream exactly (tested in tests/).
"""

from __future__ import annotations

import torch


def upstream_fetch_ids(indices: torch.Tensor, span_size: int, seen_tokens: int,
                       global_size: int, local_size: int) -> torch.Tensor:
    """Verbatim logic of upstream recall_operation_for_full, kept for equivalence tests."""
    offsets = torch.arange(-span_size // 2, (span_size + 1) // 2, device=indices.device)
    fetch_seq_ids = (indices[:, None] + offsets[None, :]).view(-1).contiguous()
    fetch_seq_ids = fetch_seq_ids.clamp(0, seen_tokens - 1 - global_size - local_size)
    fetch_seq_ids = torch.unique(fetch_seq_ids) + global_size
    fetch_seq_ids, _ = torch.sort(fetch_seq_ids, dim=-1)
    return fetch_seq_ids


def ordered_fetch_ids(indices: torch.Tensor, counts: torch.Tensor, span_size: int,
                      seen_tokens: int, global_size: int, local_size: int,
                      order: str = "position") -> torch.Tensor:
    """Token ids (absolute cache positions) of the selected spans, in layout order.

    indices: 1-D span centres relative to the middle region (after torch.unique).
    counts:  1-D votes per span centre, same length as indices.
    order:   "position" = upstream document order; "relevance" = ascending votes,
             so the most-voted span ends up last. Ties keep document order.
    """
    if order == "position":
        return upstream_fetch_ids(indices, span_size, seen_tokens, global_size, local_size)
    if order != "relevance":
        raise ValueError(f"unknown span order {order!r}")
    if indices.shape != counts.shape:
        raise ValueError("indices and counts must have the same shape")

    # Stable sort by (count ascending, position ascending).
    by_pos = torch.argsort(indices, stable=True)
    idx_p, cnt_p = indices[by_pos], counts[by_pos]
    by_cnt = torch.argsort(cnt_p, stable=True)
    span_centres = idx_p[by_cnt]

    offsets = torch.arange(-span_size // 2, (span_size + 1) // 2, device=indices.device)
    ids = (span_centres[:, None] + offsets[None, :]).reshape(-1)
    ids = ids.clamp(0, seen_tokens - 1 - global_size - local_size)

    # Overlapping spans share tokens. Keep each token's LAST occurrence, so it
    # sits with the more relevant span.
    rev = torch.flip(ids, dims=[0])
    uniq, inverse = torch.unique(rev, return_inverse=True)
    first_in_rev = torch.full((uniq.numel(),), rev.numel(), dtype=torch.long, device=ids.device)
    first_in_rev.scatter_reduce_(0, inverse, torch.arange(rev.numel(), device=ids.device), reduce="amin")
    keep_rev = torch.zeros(rev.numel(), dtype=torch.bool, device=ids.device)
    keep_rev[first_in_rev] = True
    kept = torch.flip(rev[keep_rev], dims=[0])
    return kept + global_size
