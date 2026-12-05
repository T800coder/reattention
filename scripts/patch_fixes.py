"""Wire fixes F1 and F3 into the 16-bit ReAttention package on Prajna.

F1 (cache_utils_v0921.py): re_attn_config key span_order. Absent or 'position' runs the
   upstream code path unchanged; 'relevance' calls ordered_fetch_ids (span_order.py).
F3 (re_attention_llama.py): re_attn_config key rope_mix = [theta_min, theta_max]. Absent
   runs upstream apply_rotary_pos_emb unchanged; set, it calls headwise_rope (rope_mix.py).

  python patch_fixes.py ~/opencompass/opencompass/models/re_attention --check   # report only
  python patch_fixes.py ~/opencompass/opencompass/models/re_attention           # apply both
  python patch_fixes.py ~/opencompass/opencompass/models/re_attention_int8 --int8   # Phase 5: INT8 package

The INT8 cache file keeps the F1 anchors unchanged (checked against the pinned July INT8 file),
so the same edits apply; --int8 is required so the INT8 package is never patched by accident.

Refuses unless every anchor is found the expected number of times, refuses the INT8
package, refuses a second application, and writes .bak_before_v2_fixes backups.
"""

import argparse
import os
import shutil
import sys

TAG = "# v2 F1"

IMPORT_OLD = "from .einsum_topk_fuse20240907 import einsum_topk_func\n"
IMPORT_NEW = IMPORT_OLD + f"from .span_order import ordered_fetch_ids  {TAG}\n"

BLOCK_OLD = """            if self.cache_config.recall_clip < 0:
                indices = torch.unique(indices)
            else:
                indices, counts = torch.unique(indices, return_counts=True)
                if indices.shape[-1] > self.cache_config.recall_clip:
                    _, indices_ids = torch.topk(counts, k=self.cache_config.recall_clip)
                    indices = indices[indices_ids]

            fetch_seq_ids = self.recall_operation_for_full(indices, local_size)
"""

BLOCK_NEW = f"""            span_order = self.cache_config.additional_params.get('span_order', 'position')  {TAG}
            if self.cache_config.recall_clip < 0:
                if span_order != 'position':  {TAG}
                    raise ValueError('span_order requires recall_clip >= 0')  {TAG}
                indices = torch.unique(indices)
            else:
                indices, counts = torch.unique(indices, return_counts=True)
                if indices.shape[-1] > self.cache_config.recall_clip:
                    _, indices_ids = torch.topk(counts, k=self.cache_config.recall_clip)
                    indices = indices[indices_ids]
                    counts = counts[indices_ids]  {TAG}

            if span_order == 'position':  {TAG}: upstream path, unchanged
                fetch_seq_ids = self.recall_operation_for_full(indices, local_size)
            else:  {TAG}
                fetch_seq_ids = ordered_fetch_ids(  {TAG}
                    indices, counts, self.cache_config.span_size, self._seen_tokens,
                    self.cache_config.global_size, local_size, order=span_order)
"""

F3_TAG = "# v2 F3"
LLAMA_IMPORT_OLD = "import torch\n"
LLAMA_IMPORT_NEW = f"import torch\nfrom .rope_mix import headwise_rope  {F3_TAG}\n"
ROPE_OLD = """        cos, sin = self.rotary_emb(value_states, position_ids_for_pe)  # 
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
"""
ROPE_NEW = f"""        cos, sin = self.rotary_emb(value_states, position_ids_for_pe)  # 
        _rope_mix = self.config.re_attn_config.additional_params.get('rope_mix')  {F3_TAG}
        if _rope_mix is None:  {F3_TAG}: upstream path, unchanged
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        else:  {F3_TAG}
            query_states, key_states = headwise_rope(query_states, key_states, position_ids_for_pe,  {F3_TAG}
                                                     float(_rope_mix[0]), float(_rope_mix[1]))
"""

FILES = {
    "cache_utils_v0921.py": (TAG, [(IMPORT_OLD, IMPORT_NEW, 1), (BLOCK_OLD, BLOCK_NEW, 1)], "span_order.py"),
    "re_attention_llama.py": (F3_TAG, [(LLAMA_IMPORT_OLD, LLAMA_IMPORT_NEW, 1), (ROPE_OLD, ROPE_NEW, 2)], "rope_mix.py"),
}


def patch_text(text: str, fname: str = "cache_utils_v0921.py") -> str:
    tag, edits, _ = FILES[fname]
    if tag in text:
        raise SystemExit(f"STOP: {fname} already carries the v2 patch")
    for old, new, want in edits:
        n = text.count(old)
        if n != want:
            raise SystemExit(f"STOP: anchor in {fname} found {n} times, expected {want}:\n{old}")
        text = text.replace(old, new)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package_dir")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--int8", action="store_true", help="the target is the INT8 package (Phase 5)")
    a = ap.parse_args()
    is_int8 = "_quantize_kv" in open(os.path.join(a.package_dir, "cache_utils_v0921.py")).read()
    if is_int8 and not a.int8:
        raise SystemExit("STOP: this is the INT8 package; pass --int8 to patch it (Phase 5 only)")
    if a.int8 and not is_int8:
        raise SystemExit("STOP: --int8 given but this is not the INT8 package")
    new = {f: patch_text(open(os.path.join(a.package_dir, f)).read(), f) for f in FILES}
    if a.check:
        print("all anchors found; both patches would apply cleanly")
        return
    here = os.path.dirname(os.path.abspath(__file__))
    for fname, text in new.items():
        target = os.path.join(a.package_dir, fname)
        shutil.copy2(target, target + ".bak_before_v2_fixes")
        helper = FILES[fname][2]
        shutil.copy2(os.path.join(here, "..", "reattn_v2", helper), os.path.join(a.package_dir, helper))
        open(target, "w").write(text)
        print("patched", target, "and copied", helper)


if __name__ == "__main__":
    sys.exit(main())
