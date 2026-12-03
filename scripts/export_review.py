#!/usr/bin/env python
"""Collect dataset, training and calibration results into one JSON file for the review page.

    python scripts/export_review.py --data data/lattice_v1 --model runs/flow_v1 --out review.json

Arrays are stored as base64-encoded uint8 (fractions x 250) or uint16 (radius deviations
+ 32768) to keep the file small.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from refm import stats
from refm.data import load_rings


def clean(obj):
    """Replace NaN/inf by None recursively, so the output is strict JSON."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    return obj


def b64_u8(a) -> str:
    a = np.nan_to_num(np.asarray(a, float), nan=0.0)
    return base64.b64encode(np.round(np.clip(a, 0, 1) * 250).astype(np.uint8).tobytes()).decode()


def b64_i16(a) -> str:
    a = np.nan_to_num(np.asarray(a, float))
    return base64.b64encode(np.clip(np.round(a), -32767, 32767).astype("<i2").tobytes()).decode()


def b64_u16(a) -> str:
    a = np.nan_to_num(np.asarray(a, float))
    return base64.b64encode(np.clip(np.round(a), 0, 65535).astype("<u2").tobytes()).decode()


def viewer_entry(tr, n_bins, row):
    """Full trajectory for the colony viewer: fraction (u8), radius x10 (u16), folded bins (u8)."""
    t = tr.pool(n_bins)
    return {"T": t.n_frames, "N": n_bins, "time": t.time.tolist(), "treat": t.treatment_on.astype(int).tolist(),
            "f": b64_u8(t.fraction), "r10": b64_u16(t.radius * 10),
            "fold": base64.b64encode((t.n_crossings > 1).astype(np.uint8).tobytes()).decode(), **row}


def kymo(tr, n_bins):
    t = tr.pool(n_bins)
    dr = t.radius - t.radius.mean(1, keepdims=True)
    return {"T": t.n_frames, "N": n_bins, "time": t.time.tolist(), "treat": t.treatment_on.astype(int).tolist(),
            "f": b64_u8(t.fraction), "dr": b64_i16(dr), "mean_r": np.round(t.radius.mean(1), 1).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-bins", type=int, default=256)
    ap.add_argument("--examples", type=int, nargs="+", default=None, help="colony indices to show")
    ap.add_argument("--viewer", type=int, default=14, help="colonies in the interactive viewer")
    ap.add_argument("--members", type=int, default=3, help="ensemble members per calibration colony and kind")
    args = ap.parse_args()

    data = Path(args.data)
    trajs, attrs = load_rings(data / "rings_full.h5")
    out = {"dataset": {"n": len(trajs), "n_bins_full": trajs[0].n_bins, "frames": trajs[0].n_frames,
                       "split": {s: sum(t.meta["split"] == s for t in trajs) for s in ("train", "valid")},
                       "seconds_per_colony": float(np.mean([t.meta.get("seconds", np.nan) for t in trajs]))}}
    rows = []
    for i, t in enumerate(trajs):
        p = t.pool(args.n_bins)
        s = stats.summarize(p)
        a = t.meta["attrs"]
        rows.append({
            "i": i, "split": t.meta["split"], "fitness": round(a["proliferation_difference"], 4),
            "mixing": round(a["colony_mixing_ratio"], 3), "onset": None if np.isnan(stats.treatment_onset(t)) else
            float(stats.treatment_onset(t)), "treated_share": round(float(np.mean(t.treatment_on)), 3),
            "r_start": round(float(s.resistant_fraction[0]), 3), "r_end": round(float(s.resistant_fraction[-1]), 3),
            "sectors_start": int(s.sector_count[0]), "sectors_end": int(s.sector_count[-1]),
            "radius_end": round(float(s.mean_radius[-1])), "bulge_end": round(float(s.bulge[-1])),
            "fold_max": round(float(np.max(t.fold_fraction)), 4),
            "takeover": None if np.isnan(s.takeover_time) else round(float(s.takeover_time), 1),
        })
    out["dataset"]["colonies"] = rows
    examples = args.examples
    if examples is None:  # pick contrasting cases: near-neutral with treatment, S-favoured, R-favoured
        order = sorted(range(len(rows)), key=lambda i: abs(rows[i]["fitness"]))
        neutral = [i for i in order if rows[i]["onset"] is not None and rows[i]["sectors_start"] > 5][:1]
        s_fav = [i for i in range(len(rows)) if rows[i]["fitness"] > 0.1][:1]
        r_fav = [i for i in range(len(rows)) if rows[i]["fitness"] < -0.1 and rows[i]["onset"] is not None][:1]
        examples = neutral + s_fav + r_fav
    out["dataset"]["examples"] = [dict(kymo(trajs[i], args.n_bins), **rows[i]) for i in examples]
    # colonies for the interactive viewer: spread over fitness, treated and untreated
    order = np.argsort([r["fitness"] for r in rows])
    pick = sorted(set(int(order[k]) for k in np.linspace(0, len(order) - 1, args.viewer).round().astype(int)))
    out["viewer"] = [viewer_entry(trajs[i], args.n_bins, rows[i]) for i in pick]

    model = Path(args.model)
    hist = json.loads((model / "history.json").read_text())
    cfg = json.loads((model / "config.json").read_text())
    out["training"] = {"history": hist, "config": cfg}
    log = model / "train.log"
    if log.exists():
        out["training"]["log_head"] = log.read_text().splitlines()[:2]

    out["calibrations"] = {}
    for name, label in (("calibration", "treated"), ("calibration_untreated", "untreated")):
        cal_dir = model / name
        if not (cal_dir / "calibration.json").exists():
            continue
        cal = json.loads((cal_dir / "calibration.json").read_text())
        for key, res in cal.items():
            ens = {}
            for kind in ("sim", "model", "baseline"):
                f = cal_dir / f"{key}_{kind}.h5"
                if f.exists():
                    members, _ = load_rings(f)
                    ens[kind] = [kymo(m, args.n_bins) for m in members[: args.members]]
            res["members"] = ens
        out["calibrations"][label] = cal
        if (cal_dir / "ablation.json").exists():
            out.setdefault("ablation", json.loads((cal_dir / "ablation.json").read_text()))
    Path(args.out).write_text(json.dumps(clean(out), separators=(",", ":"), allow_nan=False))
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
