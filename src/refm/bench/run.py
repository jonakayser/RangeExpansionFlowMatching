"""Run methods on a built suite and write comparable results."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..data.format import save_rings
from .build import load_case
from .methods import CaseInput, timed_predict
from .metrics import HEADLINE, birth_rate, compare, reference, summarize


def _clean(obj):
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


def suite_cases(suite_dir: Path) -> dict[str, dict]:
    manifest = json.loads((suite_dir / "manifest.json").read_text())
    if not manifest.get("complete"):
        raise RuntimeError(f"suite in {suite_dir} is not completely built")
    return {c["case_id"]: c for c in manifest["suite"]["cases"]}, manifest


def reference_stats(suite_dir: Path, out_dir: Path) -> dict:
    """Simulator statistics and noise floors per case (cached in ``reference.json``).

    A cache written before ``sector_births`` existed gets that entry added (the rest is kept)."""
    path = out_dir / "reference.json"
    cases, manifest = suite_cases(suite_dir)
    n = manifest["suite"]["eval_bins"]
    if path.exists():
        cached = json.loads(path.read_text())
        missing = [cid for cid, r in cached["cases"].items() if "sector_births" not in r]
        for cid in missing:
            _, sims = load_case(suite_dir, cid)
            cached["cases"][cid]["sector_births"] = birth_rate([s.pool(n) for s in sims])
        if missing:
            path.write_text(json.dumps(_clean(cached)))
        return cached
    ref = {}
    for cid, c in cases.items():
        _, sims = load_case(suite_dir, cid)
        ref[cid] = reference([s.pool(n) for s in sims], c["onset"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean({"suite_checksum": manifest["suite_checksum"], "cases": ref})))
    return json.loads(path.read_text())


def run_method(method, suite_dir: str | Path, out_dir: str | Path, *, members: int | None = None, seed: int = 0,
               save_members: int = 2, log=print) -> dict:
    suite_dir, out_dir = Path(suite_dir), Path(out_dir)
    cases, manifest = suite_cases(suite_dir)
    suite = manifest["suite"]
    members = members or suite["members"]
    n_eval = suite["eval_bins"]
    native = getattr(method, "n_bins", None)
    if native is not None and native % n_eval:
        raise ValueError(f"{method.label} works at {native} bins, which the suite's evaluation resolution "
                         f"({n_eval} bins) does not divide")
    ref = reference_stats(suite_dir, out_dir)["cases"]
    per_case, timing = {}, {}
    mdir = out_dir / method.label.replace(":", "_").replace("/", "_")
    mdir.mkdir(parents=True, exist_ok=True)
    for i, (cid, c) in enumerate(cases.items()):
        hist, sims = load_case(suite_dir, cid)
        plan = np.asarray(sims[0].meta["treatment_plan"], float)
        x = CaseInput(case_id=cid, history=hist, plan=plan, out_times=np.asarray(sims[0].time, float))
        pred, secs = timed_predict(method, x, members, seed + i)
        timing[cid] = secs
        res = compare([s.pool(n_eval) for s in sims], [p.pool(n_eval) for p in pred], c["onset"])
        per_case[cid] = res
        if save_members:
            save_rings(mdir / f"{cid}_members.h5", pred[:save_members], time_unit="step")
        log(f"  {method.label} {cid}: " + ", ".join(
            f"{m} {res[m]:.3g}" for m in HEADLINE if res[m] is not None) + f" ({secs:.1f}s)")
    floors = {cid: ref[cid]["floor"] for cid in cases}
    result = {
        "method": method.label, "suite": suite["name"], "suite_checksum": manifest["suite_checksum"],
        "members": members, "seed": seed, "eval_bins": n_eval, "native_bins": getattr(method, "n_bins", None),
        "seconds_per_case": float(np.mean(list(timing.values()))), "timing": timing,
        "summary": summarize(per_case, cases, floors, {cid: ref[cid]["sector_births"] for cid in cases}),
        "cases": per_case,
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    (mdir / "result.json").write_text(json.dumps(_clean(result)))
    return result


def report(out_dir: str | Path, methods: list[str] | None = None) -> str:
    """Markdown comparison of all results in ``out_dir`` (written to ``report.md`` and ``summary.json``)."""
    out_dir = Path(out_dir)
    results = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*/result.json"))]
    if methods:
        results = [r for r in results if r["method"] in methods]
    if not results:
        raise RuntimeError(f"no results in {out_dir}")
    ref = json.loads((out_dir / "reference.json").read_text())
    groups = list(results[0]["summary"].keys())
    names = {"final_fraction_w1": "Final resistant fraction (W1)", "takeover_w1": "Takeover time (W1, steps)",
             "survival_brier": "Sector survival (Brier)", "radius_drift": "Radius drift (cells)"}
    lines = [f"# Benchmark `{results[0]['suite']}`", "",
             f"Suite checksum `{ref['suite_checksum'][:16]}`, {results[0]['members']} members per method, "
             f"evaluated at {results[0]['eval_bins']} bins. Lower is better; the noise floor is what two "
             "independent half-size simulator ensembles score against each other.", ""]
    for g in groups:
        n = results[0]["summary"][g]["n"]
        # the simulator's rate is stored with results scored since the metric was added
        sim_b = next((r["summary"][g]["sector_births_sim"] for r in results
                      if r["summary"][g].get("sector_births_sim") is not None), None)
        lines += [f"## {g} ({n} cases)", "", "| Method | " + " | ".join(names[m] for m in HEADLINE) +
                  " | Sector births / 100 steps | Coverage 80 % | Fractional bins | s / case |",
                  "|---|" + "---:|" * (len(HEADLINE) + 4)]
        floor_row = results[0]["summary"][g]
        lines.append("| *noise floor* | " + " | ".join(
            "–" if floor_row[m + "_floor"] is None else f"{floor_row[m + '_floor']:.3g}" for m in HEADLINE)
            + (" | – |" if sim_b is None else f" | {sim_b:.3g} (simulator) |") + " | | |")
        for r in results:
            s = r["summary"][g]
            b = s.get("sector_births")
            births = ("–" if b is None else f"{b:.3g} ({b / sim_b:.1f}×)" if sim_b else f"{b:.3g}")
            lines.append(f"| {r['method']} | " + " | ".join("–" if s[m] is None else f"{s[m]:.3g}" for m in HEADLINE)
                         + f" | {births} | {s['coverage80']:.2f} | {s['fractional_bins']:.3f} | "
                         f"{r['seconds_per_case']:.1f} |")
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(_clean({
        "suite": results[0]["suite"], "checksum": ref["suite_checksum"],
        "methods": {r["method"]: {"summary": r["summary"], "seconds_per_case": r["seconds_per_case"],
                                  "native_bins": r["native_bins"]} for r in results}})))
    return text
