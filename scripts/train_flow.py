#!/usr/bin/env python
"""Train the conditional flow-matching ring model on a lattice dataset.

    python scripts/train_flow.py --data data/lattice_v1 --out runs/flow_v1 --steps 4000

``--data`` is a directory written by generate_lattice_dataset.py (uses rings_full.h5,
or the shards while generation is still running) or a ring file; the train/valid split
comes from each trajectory's ``meta["split"]``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from refm.data import load_rings
from refm.ml.flow import TrainConfig, train


def load_split(path: str):
    p = Path(path)
    if p.is_dir():
        full = p / "rings_full.h5"
        files = [full] if full.exists() else sorted((p / "shards").glob("colony_*.h5"))
    else:
        files = [p]
    trajs = [tr for f in files for tr in load_rings(f)[0]]
    train_set = [t for t in trajs if t.meta.get("split", "train") == "train"]
    valid_set = [t for t in trajs if t.meta.get("split") == "valid"]
    if not valid_set:  # e.g. while only training shards exist
        valid_set, train_set = train_set[-max(1, len(train_set) // 8):], train_set[: -max(1, len(train_set) // 8)]
    return train_set, valid_set


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    for name, field in TrainConfig.__dataclass_fields__.items():
        default = field.default
        if isinstance(default, tuple):
            ap.add_argument(f"--{name.replace('_', '-')}", type=int, nargs="+", default=list(default))
        else:
            ap.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    args = vars(ap.parse_args())
    data, out = args.pop("data"), args.pop("out")
    cfg = TrainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in args.items()})
    train_set, valid_set = load_split(data)
    Path(out).mkdir(parents=True, exist_ok=True)
    log_file = open(Path(out) / "train.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"{len(train_set)} train / {len(valid_set)} valid colonies; config {json.dumps(args)}")
    train(train_set, valid_set, cfg, out, log=log)


if __name__ == "__main__":
    main()
