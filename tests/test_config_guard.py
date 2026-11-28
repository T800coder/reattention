import pytest

from reattn_v2.config_guard import ConfigError, attention_scope, validate

# The corrected config used by every July ReAttention run (findings section 2).
JULY = {
    "global_size": 32, "mid_size": 4, "span_size": 32,
    "local_size": 2048, "chunk_size": 256,
    "first_prefill": 4096, "recall_type": "qk",
    "pe_original": False, "q_cache_len": 0,
    "rope_scaling": None, "recall_option": "default",
    "unique_option": "group_unique",
    "key_compress_ratio": 1, "value_compress_ratio": 1,
    "recall_clip": 63,
}


def test_july_config_fits_llama2_window_exactly():
    assert attention_scope(JULY) == 4096
    assert validate(JULY, native_window=4096) == 4096


def test_paper_config_is_rejected_for_llama2():
    paper = dict(JULY, local_size=4096, recall_clip=127)
    assert attention_scope(paper) == 8192
    with pytest.raises(ConfigError, match="exceeds native window"):
        validate(paper, native_window=4096)


def test_paper_config_fits_llama3_8k():
    paper = dict(JULY, local_size=4096, recall_clip=127)
    assert validate(paper, native_window=8192) == 8192


def test_misspelled_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown"):
        validate(dict(JULY, attn_temprature=0.9), native_window=4096)


def test_known_extra_keys_pass():
    validate(dict(JULY, attn_temperature=1.2, span_order="relevance"), native_window=4096)


def test_bad_span_order_rejected():
    with pytest.raises(ConfigError, match="span_order"):
        validate(dict(JULY, span_order="random"), native_window=4096)


def test_full_attention_baselines_skip_scope_check():
    ntk = dict(JULY, mid_size=1, recall_option="full_attn",
               rope_scaling={"type": "dynamic", "factor": 8})
    assert validate(ntk, native_window=4096) == 0


def test_rope_scaling_rejected_for_reattention():
    with pytest.raises(ConfigError, match="rope_scaling"):
        validate(dict(JULY, rope_scaling={"type": "dynamic", "factor": 2}), native_window=4096)


def test_f2_configs_fit():
    # F2: smaller selection budget, freed room given to the local window.
    for clip, local in [(31, 3072), (15, 3584)]:
        cfg = dict(JULY, recall_clip=clip, local_size=local)
        assert validate(cfg, native_window=4096) == 32 + clip * 32 + local


def test_rope_mix_validated():
    validate(dict(JULY, rope_mix=[10000.0, 13000.0]), native_window=4096)
    for bad in ([13000.0, 10000.0], [10000.0], "x", [0, 1]):
        with pytest.raises(ConfigError, match="rope_mix"):
            validate(dict(JULY, rope_mix=bad), native_window=4096)


def test_relevance_order_needs_clip():
    with pytest.raises(ConfigError):
        validate(dict(JULY, span_order="relevance", recall_clip=-1), native_window=4096)
