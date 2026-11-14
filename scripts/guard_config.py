"""Validate every model's re_attn_config in an OpenCompass eval config. Exits non-zero on any problem."""

import argparse
import sys

from mmengine.config import Config

from reattn_v2.config_guard import ConfigError, validate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--native-window", type=int, required=True)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    ok = True
    for m in cfg.models:
        rc = dict(m.get("re_attn_config") or {})
        try:
            scope = validate(rc, args.native_window)
            print(f"config ok: {m['abbr']}  scope={scope}  long_bench_cat={m.get('long_bench_cat', -1)}")
        except ConfigError as e:
            ok = False
            print(f"CONFIG ERROR in {m['abbr']}: {e}")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
