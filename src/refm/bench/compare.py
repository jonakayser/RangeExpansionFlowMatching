"""Paired comparison of methods scored on the same suite.

Every method is scored on the same test colonies, so a variant can be compared with a baseline
case by case. For each metric this gives the mean difference (variant minus baseline) over the
cases, a bootstrap interval over cases, and how many cases got better or worse. Sector births are
compared by their distance to the simulator's rate (``births_error``), because the simulator has
births of its own.

The baseline scored a second time with another sampling seed (``repeat``) shows how far a score
moves from sampling alone; a difference of that size is noise. Differences between training seeds
are not covered: that needs a second trained model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import HEADLINE, case_groups
from .run import suite_cases

METRICS = HEADLINE + ("births_error",)
NAMES = {"final_fraction_w1": "Final fraction (W1)", "takeover_w1": "Takeover (W1, steps)",
         "survival_brier": "Survival (Brier)", "radius_drift": "Radius drift (cells)",
         "births_error": "Distance to the simulator's birth rate"}
DECIMALS = {"final_fraction_w1": 3, "takeover_w1": 2, "survival_brier": 4, "radius_drift": 1, "births_error": 3}


def load_result(out_dir: str | Path, label: str) -> dict:
    path = Path(out_dir) / label.replace(":", "_").replace("/", "_") / "result.json"
    if not path.exists():
        raise FileNotFoundError(f"no result for {label} in {out_dir}")
    return json.loads(path.read_text())


def per_case(result: dict, sim_births: dict[str, float]) -> dict[str, dict]:
    """The compared metrics per case, with births as the distance to the simulator's rate."""
    out = {}
    for cid, r in result["cases"].items():
        row = {m: r.get(m) for m in HEADLINE}
        b, s = r.get("sector_births"), sim_births.get(cid)
        row["births_error"] = None if b is None or s is None else abs(b - s)
        out[cid] = row
    return out


def paired(base: dict[str, dict], other: dict[str, dict], ids, metric: str, *, n_boot: int = 4000,
           level: float = 0.9, seed: int = 0) -> dict | None:
    """Mean of other minus base over the cases ``ids`` that both have, a bootstrap interval of that
    mean over cases, and the number of cases where other is lower (better) or higher (worse)."""
    d = np.array([other[i][metric] - base[i][metric] for i in ids
                  if base[i][metric] is not None and other[i][metric] is not None], float)
    if d.size == 0:
        return None
    boot = d[np.random.default_rng(seed).integers(d.size, size=(n_boot, d.size))].mean(1)
    tail = (1 - level) / 2
    tol = 1e-12 * max(1.0, float(np.abs(d).max()))
    return {"diff": float(d.mean()), "lo": float(np.quantile(boot, tail)), "hi": float(np.quantile(boot, 1 - tail)),
            "better": int((d < -tol).sum()), "worse": int((d > tol).sum()), "n": int(d.size)}


def compare_methods(suite_dir: str | Path, out_dir: str | Path, baseline: str, methods: list[str], *,
                    repeat_dir: str | Path | None = None, n_boot: int = 4000, level: float = 0.9) -> dict:
    """Paired differences of each method against ``baseline`` for every case group.

    ``repeat_dir`` holds the same suite's results of the baseline scored with another sampling seed."""
    cases, manifest = suite_cases(Path(suite_dir))
    ref = json.loads((Path(out_dir) / "reference.json").read_text())["cases"]
    sim_births = {cid: r.get("sector_births") for cid, r in ref.items()}
    groups = case_groups(cases)

    def load(d, label):
        r = load_result(d, label)
        if r["suite_checksum"] != manifest["suite_checksum"]:
            raise ValueError(f"{label} in {d} was scored on another suite")
        return r

    base_res = load(out_dir, baseline)
    base = per_case(base_res, sim_births)

    def against(other):
        return {g: {m: paired(base, other, ids, m, n_boot=n_boot, level=level) for m in METRICS}
                for g, ids in groups.items()}

    out = {"suite": manifest["suite"]["name"], "baseline": baseline, "level": level,
           "groups": {g: len(ids) for g, ids in groups.items()},
           "methods": {m: against(per_case(load(out_dir, m), sim_births)) for m in methods}, "repeat": None}
    if repeat_dir is not None:
        rep = load(repeat_dir, baseline)
        if rep.get("seed") is not None and rep.get("seed") == base_res.get("seed"):
            raise ValueError("the repeat of the baseline used the same sampling seed")
        out["repeat"] = against(per_case(rep, sim_births))
        out["repeat_seed"] = rep.get("seed")
    return out


def _cell(p: dict | None, m: str) -> str:
    if p is None:
        return "–"
    k = DECIMALS[m]
    return f"{p['diff']:+.{k}f} ({p['lo']:+.{k}f} to {p['hi']:+.{k}f}), {p['better']}/{p['worse']}"


def compare_report(comp: dict, groups: list[str] | None = None) -> str:
    """Markdown tables of a ``compare_methods`` result, one per case group."""
    pct = round(100 * comp["level"])
    lines = [f"# Paired comparison with `{comp['baseline']}` on `{comp['suite']}`", "",
             f"Mean difference method − baseline over cases (negative is better), its {pct} % bootstrap interval "
             "over cases, and the number of cases better / worse. Sector births count as the distance to the "
             "simulator's rate.", ""]
    rows = list(comp["methods"].items())
    if comp.get("repeat"):
        rows.append((f"baseline again, sampling seed {comp.get('repeat_seed')}", comp["repeat"]))
    for g in groups or list(comp["groups"]):
        lines += [f"## {g} ({comp['groups'][g]} cases)", "",
                  "| Method | " + " | ".join(NAMES[m] for m in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
        lines += [f"| {label} | " + " | ".join(_cell(r[g][m], m) for m in METRICS) + " |" for label, r in rows]
        lines.append("")
    return "\n".join(lines)
