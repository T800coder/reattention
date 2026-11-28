import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from screen_verdict import DEPTHS, verdict  # noqa: E402


def _table(scores25, scores50):
    t = {}
    for abbr, s in zip(DEPTHS.values(), (scores25, scores50)):
        t[abbr] = dict(n=len(s), mean=sum(s) / len(s), scores=s, golds=[f"g{i}" for i in range(len(s))])
    return t


def test_passes_only_when_both_depths_gain_15():
    base = _table([10.0] * 30, [50.0] * 30)
    ok, rows = verdict(base, _table([26.0] * 30, [66.0] * 30))
    assert ok and rows["25"]["diff"] == pytest.approx(16.0)
    ok, _ = verdict(base, _table([40.0] * 30, [60.0] * 30))  # +30 and +10
    assert not ok


def test_exactly_15_passes():
    ok, _ = verdict(_table([0.0] * 30, [0.0] * 30), _table([15.0] * 30, [15.0] * 30))
    assert ok


def test_mismatched_trials_refused():
    base = _table([1.0] * 30, [1.0] * 30)
    other = _table([1.0] * 29, [1.0] * 29)
    with pytest.raises(SystemExit):
        verdict(base, other)
