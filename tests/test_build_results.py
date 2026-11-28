import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_results as B  # noqa: E402


def test_table_cells_and_not_run(tmp_path, monkeypatch):
    ci = {"datasets": {"LongBench_hotpotqa": {"mean": 32.25, "ci95": [28.1, 36.4], "check": "match"}}}
    (tmp_path / "ci.json").write_text(json.dumps(ci))
    monkeypatch.setattr(B, "RES", str(tmp_path))
    text = B.build({"rows": [{"method": "M0", "model": "Llama-2-7B-chat", "job": "270989", "ci_json": "ci.json"}]})
    assert "| M0 | 270989 | 32.25 [28.1, 36.4] | not run |" in text


def test_mismatch_refused(tmp_path, monkeypatch):
    ci = {"datasets": {"LongBench_trec": {"mean": 1.0, "ci95": [0, 2], "check": "MISMATCH"}}}
    (tmp_path / "ci.json").write_text(json.dumps(ci))
    monkeypatch.setattr(B, "RES", str(tmp_path))
    import pytest
    with pytest.raises(SystemExit):
        B.build({"rows": [{"method": "x", "model": "m", "job": "1", "ci_json": "ci.json"}]})
