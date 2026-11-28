"""Checks run on every re_attn_config before a job is submitted.

Two bugs from July motivate these checks:

1. Scope bug. The paper's config (local_size=4096, recall_clip=127) gives an
   attention scope of 32 + 127*32 + 4096 = 8192 tokens, twice Llama-2's 4096
   window. Output became garbage. check_scope() refuses any config whose scope
   exceeds the model's native window.

2. Silent-key bug. ReAttentionConfig puts any keyword it does not know into
   additional_params. A misspelled or unsupported key is then ignored with no
   error (this is how attn_temperature was silently ignored). check_keys()
   refuses unknown keys.
"""

from __future__ import annotations

# Parameters accepted directly by ReAttentionConfig.__init__ in
# cache_utils_v0921.py (upstream OpenMOSS/ReAttention).
KNOWN_DIRECT_KEYS = {
    "global_size", "mid_size", "span_size", "local_size", "chunk_size",
    "recall_clip", "recall_type", "pe_original", "first_prefill",
    "q_cache_len", "rope_scaling", "score_record", "recall_option",
    "unique_option",
}

# Keys that land in additional_params. Each one must be read from
# additional_params by the code, never with getattr on the config.
KNOWN_EXTRA_KEYS = {
    "key_compress_ratio",   # present in every July config; unused by the llama path
    "value_compress_ratio", # same
    "attn_temperature",     # read from additional_params since the July fix
    "span_order",           # fix F1; read from additional_params
    "rope_mix",             # fix F3: [theta_min, theta_max]; read from additional_params
}

RECALL_OPTIONS_WITH_SELECTION = {"default", "whole", "prefill_only", "generate_only"}
SPAN_ORDERS = {"position", "relevance"}


class ConfigError(ValueError):
    pass


def attention_scope(cfg: dict) -> int:
    """Upper bound on the compacted sequence ReAttention attends over.

    The code shrinks local_size by up to 127 tokens for 128-alignment, so the
    real scope is at most this value.
    """
    clip = cfg["recall_clip"]
    if clip is None or clip < 0:
        raise ConfigError("recall_clip must be set (>= 0); an unclipped selection has no scope bound")
    return cfg["global_size"] + clip * cfg["span_size"] + cfg["local_size"]


def check_keys(cfg: dict) -> None:
    unknown = set(cfg) - KNOWN_DIRECT_KEYS - KNOWN_EXTRA_KEYS
    if unknown:
        raise ConfigError(f"unknown re_attn_config keys (would be silently ignored): {sorted(unknown)}")
    if "span_order" in cfg and cfg["span_order"] not in SPAN_ORDERS:
        raise ConfigError(f"span_order must be one of {sorted(SPAN_ORDERS)}, got {cfg['span_order']!r}")
    if "attn_temperature" in cfg and not (cfg["attn_temperature"] > 0):
        raise ConfigError("attn_temperature must be > 0")
    if "rope_mix" in cfg:
        rm = cfg["rope_mix"]
        if not (isinstance(rm, (list, tuple)) and len(rm) == 2 and 0 < rm[0] <= rm[1]):
            raise ConfigError("rope_mix must be [theta_min, theta_max] with 0 < theta_min <= theta_max")
    if cfg.get("span_order", "position") != "position" and cfg.get("recall_clip", -1) < 0:
        raise ConfigError("span_order other than 'position' needs recall_clip >= 0")


def check_scope(cfg: dict, native_window: int) -> int:
    """Return the scope; raise if a selecting config exceeds the native window."""
    if cfg.get("recall_option", "whole") not in RECALL_OPTIONS_WITH_SELECTION:
        return 0  # full_attn baselines have no compacted scope
    scope = attention_scope(cfg)
    if scope > native_window:
        raise ConfigError(
            f"attention scope {scope} exceeds native window {native_window} "
            f"(global {cfg['global_size']} + {cfg['recall_clip']} x {cfg['span_size']} + local {cfg['local_size']})"
        )
    if cfg.get("rope_scaling") not in (None, {}):
        raise ConfigError("rope_scaling must be None for ReAttention runs; positions stay inside the native window")
    return scope


def validate(cfg: dict, native_window: int) -> int:
    check_keys(cfg)
    return check_scope(cfg, native_window)
