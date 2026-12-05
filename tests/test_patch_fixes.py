"""End-to-end test of the F1 patch on the real upstream cache class, on CPU.

Runs DynamicCache.update() in the decode path (qlen=1, which uses torch.einsum, not the
Triton kernel) for the upstream file and the patched file, and checks the two-part rule
from July: (1) default and span_order='position' give byte-identical outputs to upstream;
(2) span_order='relevance' changes the layout but keeps the same set of tokens.
Needs UPSTREAM_REATTENTION (folder with upstream cache_utils_v0921.py).
"""

import importlib.util
import os
import shutil
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = os.environ.get("UPSTREAM_REATTENTION")
pytestmark = pytest.mark.skipif(not ROOT, reason="UPSTREAM_REATTENTION not set")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def _load(pkg_dir: Path, pkg_name: str):
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(pkg_dir)]
    sys.modules[pkg_name] = pkg
    stub = types.ModuleType(f"{pkg_name}.einsum_topk_fuse20240907")
    stub.einsum_topk_func = None
    sys.modules[stub.__name__] = stub
    if (pkg_dir / "span_order.py").exists():
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.span_order", pkg_dir / "span_order.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        sys.modules[spec.name] = m
    spec = importlib.util.spec_from_file_location(f"{pkg_name}.cache_utils_v0921", pkg_dir / "cache_utils_v0921.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mods(tmp_path_factory):
    import patch_fixes as P
    up = tmp_path_factory.mktemp("up")
    shutil.copy(Path(ROOT) / "cache_utils_v0921.py", up)
    pat = tmp_path_factory.mktemp("pat")
    for f in ("cache_utils_v0921.py", "re_attention_llama.py"):
        shutil.copy(Path(ROOT) / f, pat)
    sys.argv = ["x", str(pat)]
    P.main()
    assert (pat / "span_order.py").exists() and (pat / "rope_mix.py").exists()
    llama = (pat / "re_attention_llama.py").read_text()
    assert llama.count("headwise_rope(query_states") == 2 and "from .rope_mix import headwise_rope" in llama
    return _load(up, "re_up"), _load(pat, "re_pat")


def _decode_run(mod, extra, seed=0, heads=4, dim=16, prefill=6000):
    cfg = mod.ReAttentionConfig(num_key_value_heads=heads, num_attention_heads=heads,
                                global_size=32, mid_size=4, span_size=32, local_size=2048,
                                chunk_size=256, recall_clip=63, recall_type="qk",
                                pe_original=False, recall_option="default", **extra)
    cache = mod.DynamicCache(cfg)
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(1, heads, prefill, dim, generator=g)
    v = torch.randn(1, heads, prefill, dim, generator=g)
    # Plant relevant positions picked by different numbers of heads, so their votes differ:
    # 1500 by all 4 heads, 2500 by 2 heads, 3100 by 1 head. Votes = heads that chose a span.
    q = torch.randn(1, heads, 1, dim, generator=g)
    for pos, n_heads in [(1500, 4), (2500, 2), (3100, 1)]:
        k[:, :n_heads, pos, :] += 8.0 * q[:, :n_heads, 0, :]
    cache.update(q, k, v, 0)  # first call stores the prefill
    q2 = q.clone()
    return cache.update(q2, torch.randn(1, heads, 1, dim, generator=g), torch.randn(1, heads, 1, dim, generator=g), 0)


@pytest.mark.parametrize("extra", [{}, {"span_order": "position"}])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_default_and_position_identical_to_upstream(mods, extra, seed):
    up, pat = mods
    a = _decode_run(up, {}, seed)
    b = _decode_run(pat, extra, seed)
    for x, y in zip(a, b):
        assert (x is None and y is None) or torch.equal(x, y)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_relevance_changes_layout_not_content(mods, seed):
    up, pat = mods
    ka, va, pa, _ = _decode_run(up, {}, seed)
    kb, vb, pb, _ = _decode_run(pat, {"span_order": "relevance"}, seed)
    assert ka.shape == kb.shape
    assert not torch.equal(pa, pb), "relevance mode must change the order"
    assert torch.equal(torch.sort(pa).values, torch.sort(pb).values), "same tokens selected"
    # Local window length after upstream's 128-alignment (seen = 6001 tokens).
    seen = 6001
    local = 2048 - (128 - (seen - 32 - 2048) % 128)
    assert torch.equal(pa[:, :32], pb[:, :32]) and torch.equal(pa[:, -local:], pb[:, -local:])
    sel_a, sel_b = pa[0, 32:-local], pb[0, 32:-local]
    assert torch.equal(sel_a, torch.sort(sel_a).values), "upstream keeps document order"
    # Cache positions: the most-voted span (planted at 1500) ends the selected block,
    # right before the local window; the least-voted planted span (3100) comes before it.
    assert ((sel_b[-32:] - 1500).abs() <= 16).all()
    i1500 = (sel_b == 1500).nonzero().item()
    i2500 = (sel_b == 2500).nonzero().item()
    i3100 = (sel_b == 3100).nonzero().item()
    assert i3100 < i2500 < i1500


@pytest.mark.parametrize("fname", ["cache_utils_v0921.py", "re_attention_llama.py"])
def test_patch_refuses_twice(fname):
    import patch_fixes as P
    once = P.patch_text((Path(ROOT) / fname).read_text(), fname)
    with pytest.raises(SystemExit):
        P.patch_text(once, fname)


def test_patched_llama_file_compiles():
    import patch_fixes as P
    compile(P.patch_text((Path(ROOT) / "re_attention_llama.py").read_text(), "re_attention_llama.py"), "x", "exec")


# ---- Phase 5: the same patch on the INT8 package -------------------------------------

@pytest.fixture(scope="module")
def mods_int8(tmp_path_factory):
    import subprocess
    import patch_fixes as P
    up = tmp_path_factory.mktemp("up8")
    r = subprocess.run(["patch", "-s", "-o", str(up / "cache_utils_v0921.py"), str(Path(ROOT) / "cache_utils_v0921.py"),
                        str(REPO / "patches" / "int8_kv_cache.patch")], capture_output=True)
    assert r.returncode == 0, r.stderr
    pat = tmp_path_factory.mktemp("pat8")
    shutil.copy(up / "cache_utils_v0921.py", pat)
    shutil.copy(Path(ROOT) / "re_attention_llama.py", pat)
    sys.argv = ["x", str(pat)]
    with pytest.raises(SystemExit):
        P.main()  # INT8 package without --int8 is refused
    sys.argv = ["x", str(pat), "--int8"]
    P.main()
    assert "_quantize_kv" in (pat / "cache_utils_v0921.py").read_text()
    return _load(up, "re_up8"), _load(pat, "re_pat8")


def test_int8_flag_refused_on_16bit_package(tmp_path):
    import patch_fixes as P
    for f in ("cache_utils_v0921.py", "re_attention_llama.py"):
        shutil.copy(Path(ROOT) / f, tmp_path)
    sys.argv = ["x", str(tmp_path), "--int8"]
    with pytest.raises(SystemExit):
        P.main()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_int8_default_identical_and_relevance_same_tokens(mods_int8, seed):
    up, pat = mods_int8
    a = _decode_run(up, {}, seed)
    b = _decode_run(pat, {}, seed)
    for x, y in zip(a, b):
        assert (x is None and y is None) or torch.equal(x, y)
    _, _, pa, _ = a
    _, _, pb, _ = _decode_run(pat, {"span_order": "relevance"}, seed)
    assert not torch.equal(pa, pb)
    assert torch.equal(torch.sort(pa).values, torch.sort(pb).values)
