"""Gate statistics from evaluate.py outputs. No new rollouts happen here.

  python analyze.py g1 runs/ours_dr-off_s* runs/brax_dr-off_s*
  python analyze.py g2 --algo brax runs/brax_dr-off_s[01] runs/brax_dr-on_s[01]

G1: per-seed success on the nominal plan, mean, seed spread, and a pooled paired
    McNemar (ours vs brax, same episode seeds, seeds matched by index).
G2 (pre-registered): mean success over out-of-training-range cells, DR vs
    nominal, paired per (training seed, episode seed, cell); exact McNemar per
    cell and pooled. Also writes heatmaps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import rig


def load(run: Path, plan: str) -> dict:
    f = run / f"eval_{plan}" / "final" / "episodes.jsonl"
    if not f.exists():
        raise FileNotFoundError(f"{f}: run evaluate.py --plan {plan} on {run}/final.pkl first")
    rows = [json.loads(l) for l in f.open()]
    return {(r["episode_seed"], r["friction"], r["mass_scale"]): r["success"] for r in rows}


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    n01 = int(np.sum(~a & b))  # b wins
    n10 = int(np.sum(a & ~b))  # a wins
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_only": n10, "b_only": n01, "p_exact": p}


def out_of_range(mu: float, ms: float) -> bool:
    lo, hi = rig.DR_FRICTION_RANGE
    mlo, mhi = rig.DR_MASS_SCALE_RANGE
    return not (lo <= mu <= hi and mlo <= ms <= mhi)


def g1(runs: list[Path]):
    by = {"ours": [], "brax": []}
    for r in sorted(runs):
        algo = json.loads((r / "config.json").read_text())["algo"]
        by[algo].append((r.name, load(r, "nominal")))
    table = {}
    for algo, items in by.items():
        s = [float(np.mean(list(d.values()))) for _, d in items]
        table[algo] = {"runs": [n for n, _ in items], "success": s, "mean": float(np.mean(s)) if s else None, "spread": float(np.ptp(s)) if s else None}
    a_all, b_all = [], []
    for (_, da), (_, db) in zip(by["ours"], by["brax"]):
        keys = sorted(da)
        assert keys == sorted(db), "episode plans differ"
        a_all += [da[k] for k in keys]
        b_all += [db[k] for k in keys]
    table["pooled_mcnemar_ours_vs_brax"] = mcnemar(a_all, b_all)
    if table["ours"]["mean"] is not None and table["brax"]["mean"] is not None:
        thresh = table["brax"]["mean"] - table["brax"]["spread"]
        table["G1"] = {"threshold": thresh, "pass": table["ours"]["mean"] >= thresh}
    print(json.dumps(table, indent=2))
    Path("figures").mkdir(exist_ok=True)
    Path("figures/g1.json").write_text(json.dumps(table, indent=2))


def g2(runs: list[Path], algo: str):
    arms = {"off": [], "on": []}
    for r in sorted(runs):
        c = json.loads((r / "config.json").read_text())
        if c["algo"] != algo:
            continue
        arms[c["dr"]].append((c["seed"], load(r, "grid")))
    arms = {k: dict(v) for k, v in arms.items()}
    seeds = sorted(set(arms["off"]) & set(arms["on"]))
    assert seeds, "need nominal and DR runs with matching training seeds"
    cells = [(mu, ms) for mu in rig.EVAL_FRICTIONS for ms in rig.EVAL_MASS_SCALES]
    res = {"algo": algo, "training_seeds": seeds, "cells": {}}
    pooled_off, pooled_on = [], []
    grid = {k: np.zeros((len(rig.EVAL_FRICTIONS), len(rig.EVAL_MASS_SCALES))) for k in ("off", "on")}
    for i, mu in enumerate(rig.EVAL_FRICTIONS):
        for j, ms in enumerate(rig.EVAL_MASS_SCALES):
            off, on = [], []
            for s in seeds:
                keys = sorted(k for k in arms["off"][s] if k[1] == mu and k[2] == ms)
                off += [arms["off"][s][k] for k in keys]
                on += [arms["on"][s][k] for k in keys]
            grid["off"][i, j], grid["on"][i, j] = np.mean(off), np.mean(on)
            oor = out_of_range(mu, ms)
            res["cells"][f"mu={mu}|m={ms}"] = {"nominal": float(np.mean(off)), "dr": float(np.mean(on)), "out_of_range": oor, **mcnemar(off, on)}
            if oor:
                pooled_off += off
                pooled_on += on
    res["preregistered"] = {
        "metric": "mean success over out-of-range cells",
        "nominal": float(np.mean(pooled_off)),
        "dr": float(np.mean(pooled_on)),
        "n_paired": len(pooled_off),
        **mcnemar(pooled_off, pooled_on),
    }
    in_off = [v["nominal"] for v in res["cells"].values() if not v["out_of_range"]]
    in_on = [v["dr"] for v in res["cells"].values() if not v["out_of_range"]]
    res["in_range_mean"] = {"nominal": float(np.mean(in_off)), "dr": float(np.mean(in_on))}
    res["nominal_cell"] = res["cells"][f"mu={rig.NOMINAL_FRICTION}|m=1.0"] if f"mu={rig.NOMINAL_FRICTION}|m=1.0" in res["cells"] else None
    print(json.dumps(res["preregistered"], indent=2))
    Path("figures").mkdir(exist_ok=True)
    Path(f"figures/g2_{algo}.json").write_text(json.dumps(res, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (title, M, cmap, vmin) in zip(
        axes,
        [("nominal training", grid["off"], "viridis", 0), ("DR training", grid["on"], "viridis", 0), ("DR - nominal", grid["on"] - grid["off"], "RdBu", -1)],
    ):
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=1, origin="lower")
        ax.set_xticks(range(len(rig.EVAL_MASS_SCALES)), [f"{m}x" for m in rig.EVAL_MASS_SCALES])
        ax.set_yticks(range(len(rig.EVAL_FRICTIONS)), [str(f) for f in rig.EVAL_FRICTIONS])
        ax.set_xlabel("cube mass")
        ax.set_ylabel("cube-finger friction")
        ax.set_title(title)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                oor = out_of_range(rig.EVAL_FRICTIONS[i], rig.EVAL_MASS_SCALES[j])
                ax.text(j, i, f"{M[i, j]:.2f}" + ("*" if oor else ""), ha="center", va="center", color="w" if cmap == "viridis" else "k", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Success on held-out physics ({algo} PPO, {len(seeds)} seeds; * = outside DR training range)")
    fig.tight_layout()
    fig.savefig(f"figures/g2_{algo}.png", dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gate", choices=["g1", "g2"])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--algo", default="brax")
    a = p.parse_args()
    g1(a.runs) if a.gate == "g1" else g2(a.runs, a.algo)


if __name__ == "__main__":
    main()
