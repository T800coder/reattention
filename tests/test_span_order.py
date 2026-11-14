import torch
import pytest

from reattn_v2.span_order import ordered_fetch_ids, upstream_fetch_ids

SPAN = 32
GLOBAL = 32
LOCAL = 2048
SEEN = 64_000


def _case(seed, n=63, mid=SEEN - GLOBAL - LOCAL):
    g = torch.Generator().manual_seed(seed)
    idx = torch.unique(torch.randint(0, mid, (n,), generator=g))
    counts = torch.randint(1, 30, idx.shape, generator=g)
    return idx, counts


@pytest.mark.parametrize("seed", range(20))
def test_position_mode_equals_upstream(seed):
    idx, counts = _case(seed)
    a = ordered_fetch_ids(idx, counts, SPAN, SEEN, GLOBAL, LOCAL, order="position")
    b = upstream_fetch_ids(idx, SPAN, SEEN, GLOBAL, LOCAL)
    assert torch.equal(a, b)


@pytest.mark.parametrize("seed", range(20))
def test_relevance_mode_keeps_the_same_tokens(seed):
    idx, counts = _case(seed)
    pos = ordered_fetch_ids(idx, counts, SPAN, SEEN, GLOBAL, LOCAL, order="position")
    rel = ordered_fetch_ids(idx, counts, SPAN, SEEN, GLOBAL, LOCAL, order="relevance")
    assert rel.numel() == pos.numel()
    assert torch.equal(torch.sort(rel).values, pos)
    assert torch.unique(rel).numel() == rel.numel()


def test_most_voted_span_is_last_and_in_order():
    idx = torch.tensor([1000, 5000, 9000])
    counts = torch.tensor([3, 9, 1])  # span at 5000 is the most voted
    rel = ordered_fetch_ids(idx, counts, SPAN, SEEN, GLOBAL, LOCAL, order="relevance")
    tail = rel[-SPAN:] - GLOBAL
    assert torch.equal(tail, torch.arange(5000 - 16, 5000 + 16))
    head = rel[:SPAN] - GLOBAL  # least voted (count 1) first
    assert torch.equal(head, torch.arange(9000 - 16, 9000 + 16))


def test_ties_keep_document_order():
    idx = torch.tensor([7000, 2000])
    counts = torch.tensor([4, 4])
    rel = ordered_fetch_ids(idx, counts, SPAN, SEEN, GLOBAL, LOCAL, order="relevance")
    assert rel[0] - GLOBAL == 2000 - 16


def test_overlapping_tokens_go_to_the_more_relevant_span():
    idx = torch.tensor([1000, 1010])  # spans overlap on tokens 994..1015
    counts = torch.tensor([9, 2])     # 1000 is more relevant, so it comes last
    rel = ordered_fetch_ids(idx, counts, SPAN, SEEN, GLOBAL, LOCAL, order="relevance") - GLOBAL
    assert torch.equal(rel[-SPAN:], torch.arange(1000 - 16, 1000 + 16))
    assert torch.equal(rel[:-SPAN], torch.arange(1016, 1010 + 16))


def test_unknown_order_rejected():
    idx, counts = _case(0)
    with pytest.raises(ValueError):
        ordered_fetch_ids(idx, counts, SPAN, SEEN, GLOBAL, LOCAL, order="random")
