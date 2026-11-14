import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_with_ci as s  # noqa: E402


def _write(d, name, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps({str(i): r for i, r in enumerate(rows)}))


def test_partitions_are_joined_in_numeric_order(tmp_path):
    base = tmp_path / "predictions" / "m"
    for part in (0, 1, 2, 10):
        _write(base, f"ds_{part}.json", [{"prediction": f"p{part}-{i}", "gold": "g"} for i in range(12)])
    rows = s.load_predictions(str(tmp_path), "m", "ds")
    assert len(rows) == 48
    assert [r["prediction"] for r in rows[:2]] == ["p0-0", "p0-1"]
    assert rows[-1]["prediction"] == "p10-11"
    assert rows[24]["prediction"] == "p2-0"  # within a file, keys sorted as ints


def test_whole_file_preferred(tmp_path):
    base = tmp_path / "predictions" / "m"
    _write(base, "ds.json", [{"prediction": "x", "gold": "g"}])
    assert len(s.load_predictions(str(tmp_path), "m", "ds")) == 1


def test_missing_dataset_returns_none(tmp_path):
    assert s.load_predictions(str(tmp_path), "m", "nope") is None
