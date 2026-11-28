"""Execute every derived config against the July base files with OpenCompass stubbed out,
and check that each run changes exactly what it declares and nothing else."""

import contextlib
import copy
import importlib.abc
import importlib.machinery
import sys
import types
from pathlib import Path

import pytest

from reattn_v2.config_guard import validate
from reattn_v2.derive import MARK, derive
from reattn_v2.runs import RUNS

FIX = Path(__file__).parent / "fixtures"


class _Stub(types.ModuleType):
    """Any attribute is a fake dataset list or class, so imports from configs resolve."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name.endswith("datasets"):
            return [{"abbr": f"{self.__name__.split('.')[-1]}::{name}",
                     "reader_cfg": {"input_columns": ["x"]}}]
        return type(name, (), {})


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {"opencompass", "mmengine"}:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _Stub(spec.name)
        m.__path__ = []
        if spec.name == "mmengine.config":
            m.read_base = contextlib.nullcontext
        return m

    def exec_module(self, module):
        pass


@pytest.fixture
def run_config():
    finder = _Finder()
    sys.meta_path.insert(0, finder)
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in {"opencompass", "mmengine"}}
    for k in saved:
        del sys.modules[k]

    def _exec(text):
        ns = {"__name__": "cfg"}
        exec(compile(text, "cfg.py", "exec"), ns)
        return ns

    yield _exec
    sys.meta_path.remove(finder)
    for k in [k for k in sys.modules if k.split(".")[0] in {"opencompass", "mmengine"}]:
        del sys.modules[k]
    sys.modules.update(saved)


def _plain(model):
    m = copy.deepcopy({k: v for k, v in model.items() if k != "type"})
    m["type"] = model["type"].__name__
    return m


@pytest.mark.parametrize("run", RUNS, ids=lambda r: r.name)
def test_derived_config_changes_only_what_it_declares(run_config, run):
    base_text = (FIX / run.base).read_text()
    base = run_config(base_text)
    new = run_config(derive(base_text, run))

    assert new["work_dir"] == run.work_dir
    assert len(new["models"]) == 1
    bm, nm = _plain(base["models"][0]), _plain(new["models"][0])

    allowed = {"abbr", "re_attn_config", "type"} | set(run.model)
    for k in set(bm) | set(nm):
        if k not in allowed:
            assert bm.get(k) == nm.get(k), f"undeclared change to {k}"
    assert nm["abbr"] == run.abbr
    for k, v in run.model.items():
        assert nm[k] == v
    for k in set(bm["re_attn_config"]) | set(nm["re_attn_config"]):
        want = run.re_attn.get(k, bm["re_attn_config"].get(k))
        assert nm["re_attn_config"].get(k) == want, k
    assert nm["type"] == (run.model_class or bm["type"])

    # The July base's own re_attn_config dict must not be mutated.
    assert _plain(run_config(base_text)["models"][0]) == bm

    validate(nm["re_attn_config"], run.native_window)
    assert len(new["datasets"]) >= 1
    assert "_d" not in new


def test_new_tasks_are_the_declared_ones(run_config):
    run = next(r for r in RUNS if r.name == "p2_m0_new4")
    ns = run_config(derive((FIX / run.base).read_text(), run))
    names = sorted(d["abbr"].split("::")[1] for d in ns["datasets"])
    assert names == sorted(f"LongBench_{t}_datasets" for t in ["multifieldqa_en", "qasper", "trec", "gov_report"])


def test_smoke_run_limits_samples(run_config):
    run = next(r for r in RUNS if r.name == "p4_l3_smoke")
    ns = run_config(derive((FIX / run.base).read_text(), run))
    assert all(d["reader_cfg"]["test_range"] == "[0:10]" for d in ns["datasets"])


def test_july_lines_are_kept_verbatim():
    for run in RUNS:
        base_text = (FIX / run.base).read_text()
        out = derive(base_text, run)
        kept = [l for l in base_text.splitlines() if l.strip()]
        out_lines = out.split(MARK)[0].splitlines()
        assert all(l in out_lines for l in kept), run.name


def test_cannot_derive_from_a_derived_file():
    run = RUNS[0]
    once = derive((FIX / run.base).read_text(), run)
    with pytest.raises(ValueError):
        derive(once, run)
