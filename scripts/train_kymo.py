#!/usr/bin/env python
"""Train the whole-trajectory (kymograph) flow model on a lattice dataset.

CPU-sized default (128 bins, 16 frames x 8 steps):

    python scripts/train_kymo.py --data data/lattice_v2 --out runs/kymo_v2 --steps 3000

GPU-sized (see docs/gpu_windows.md):

    python scripts/train_kymo.py --data data/lattice_v2 --out runs/kymo_v2_gpu --n-bins 512 --frames 32 --dt 4 \
        --width 64 --mults 1 2 2 4 4 --batch-size 32 --steps 20000 --device cuda

Attention options (off by default; see refm.ml.kymo): ``--t-attn``, ``--t-attn-window 2``,
``--a-attn-levels 2``, ``--hist-film``; switch a default-on option off with ``--t-attn-history false``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from refm.ml.data import load_split
from refm.ml.kymo import KymoConfig, train_kymo


def _bool(s: str) -> bool:
    if s.lower() in ("1", "true", "yes", "on"):
        return True
    if s.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {s!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    for name, field in KymoConfig.__dataclass_fields__.items():
        default = field.default
        if isinstance(default, tuple):
            ap.add_argument(f"--{name.replace('_', '-')}", type=int, nargs="+", default=list(default))
        elif isinstance(default, bool):  # --flag switches on; --flag false switches off
            ap.add_argument(f"--{name.replace('_', '-')}", type=_bool, nargs="?", const=True, default=default)
        else:
            ap.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    args = vars(ap.parse_args())
    data, out = args.pop("data"), args.pop("out")
    cfg = KymoConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in args.items()})
    train_set, valid_set = load_split(data)
    Path(out).mkdir(parents=True, exist_ok=True)
    log_file = open(Path(out) / "train.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"{len(train_set)} train / {len(valid_set)} valid colonies; config {json.dumps(args)}")
    train_kymo(train_set, valid_set, cfg, out, log=log)


if __name__ == "__main__":
    main()
