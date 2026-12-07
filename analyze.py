"""Gate statistics from evaluate.py outputs. No new rollouts happen here.

  python analyze.py g1 runs/ours_dr-off_s* runs/brax_dr-off_s*
  python analyze.py g2 --algo brax runs/brax_dr-off_s[01] runs/brax_dr-on_s[01]

G1: per-seed success on the nominal plan, mean, seed spread, and a pooled paired
    McNemar (ours vs brax, same episode seeds, seeds matched by index).
    Secondary (pre-registered 2026-12-06, after Phase 0 and before any of our
    runs): Brax saturates the 5 cm gate (99.7%), so also report success at
    2 cm, median final distance, and a paired Wilcoxon on final distance.
    The gate itself is unchanged.
G2 (pre-registered): mean success over out-of-training-range cells, DR vs
    nominal, paired per (training seed, episode seed, cell); exact McNemar per
    cell and pooled. Also writes heatmaps.
    Guard (pre-registered 2026-12-06, after Phase 1 and before any DR run):
    in Phase 1, success stayed at 0 until a seed-dependent epoch and then
    jumped to ~1; one Brax seed took off only at epoch 30 of 30. A G2 run that
    never takes off would make G2 measure takeoff luck, not robustness. So G2
    records each run's last-checkpoint nominal success (from curves.py) and
    flags runs below curves.TAKEOFF. The primary metric is unchanged and still
    uses every run; if any run is flagged, G2 is reported as confounded, with
    a secondary pooled result over the training seeds where both arms took off.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import rig

FIG = Path("results/figures")


def load(run: Path, plan: str) -> dict:
    f = run / f"eval_{plan}" / "final" / "episodes.jsonl"
    if not f.exists():
        raise FileNotFoundError(f"{f}: run evaluate.py --plan {plan} on {run}/final.pkl first")
    rows = [json.loads(l) for l in f.open()]
    return {(r["episode_seed"], r["friction"], r["mass_scale"]): r["success"] for r in rows}


def load_dist(run: Path, plan: str) -> dict:
    f = run / f"eval_{plan}" / "final" / "episodes.jsonl"
    rows = [json.loads(l) for l in f.open()]
    # A terminated episode cannot count as close: treat its distance as infinite.
    return {(r["episode_seed"], r["friction"], r["mass_scale"]): (r["final_dist"] if not r["terminated"] else float("inf")) for r in rows}


def last_ckpt_nominal(run: Path) -> float:
    cks = sorted(run.glob("ckpt_*.pkl"))
    assert cks, f"{run}: no checkpoints"
    f = run / "eval_nominal" / cks[-1].stem / "summary.json"
    if not f.exists():
        raise FileNotFoundError(f"{f}: run curves.py on {run} first (scripts/03 does)")
    return json.loads(f.read_text())["success_rate"]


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
    runs_by_name = {r.name: r for r in runs}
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

    # Secondary metrics (see module docstring).
    from scipy.stats import wilcoxon

    dist = {algo: [load_dist(Path(runs_by_name[n]), "nominal") for n, _ in items] for algo, items in by.items()}
    for algo in by:
        ds = [np.array([d[k] for k in sorted(d)]) for d in dist[algo]]
        table[algo]["success_at_2cm"] = [float(np.mean(x < 0.02)) for x in ds]
        table[algo]["median_final_dist_m"] = [float(np.median(x)) for x in ds]
    da_all, db_all = [], []
    for d_ours, d_brax in zip(dist["ours"], dist["brax"]):
        keys = sorted(d_ours)
        da_all += [d_ours[k] for k in keys]
        db_all += [d_brax[k] for k in keys]
    if da_all:
        a2, b2 = np.array(da_all), np.array(db_all)
        finite = np.isfinite(a2) & np.isfinite(b2)
        diff = a2[finite] - b2[finite]
        table["secondary_paired_final_dist"] = {
            "median_diff_ours_minus_brax_m": float(np.median(diff)) if diff.size else None,
            "wilcoxon_p": float(wilcoxon(a2[finite], b2[finite]).pvalue) if diff.size and np.any(diff != 0) else 1.0,
            "n_pairs": int(finite.sum()),
            "n_terminated_excluded": int((~finite).sum()),
        }
        table["pooled_mcnemar_2cm_ours_vs_brax"] = mcnemar(list(a2 < 0.02), list(b2 < 0.02))
    if table["ours"]["mean"] is not None and table["brax"]["mean"] is not None:
        thresh = table["brax"]["mean"] - table["brax"]["spread"]
        table["G1"] = {"threshold": thresh, "pass": table["ours"]["mean"] >= thresh}
    print(json.dumps(table, indent=2))
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "g1.json").write_text(json.dumps(table, indent=2))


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
    learned, run_seed = {}, {}
    for r in sorted(runs):
        c = json.loads((r / "config.json").read_text())
        if c["algo"] == algo and c["seed"] in seeds:
            learned[r.name], run_seed[r.name] = last_ckpt_nominal(r), c["seed"]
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
    from curves import TAKEOFF

    flagged = [k for k, v in learned.items() if v < TAKEOFF]
    took_off = [s for s in seeds if s not in {run_seed[k] for k in flagged}]
    sec_off, sec_on = [], []
    for s in took_off:
        for k in sorted(k for k in arms["off"][s] if out_of_range(k[1], k[2])):
            sec_off.append(arms["off"][s][k])
            sec_on.append(arms["on"][s][k])
    res["takeoff_guard"] = {
        "last_ckpt_nominal_success": learned,
        "threshold": TAKEOFF,
        "flagged_runs": flagged,
        "confounded": bool(flagged),
        "secondary_seeds_both_took_off": took_off,
        "secondary_preregistered": (
            {"nominal": float(np.mean(sec_off)), "dr": float(np.mean(sec_on)), "n_paired": len(sec_off), **mcnemar(sec_off, sec_on)} if flagged and sec_off else None
        ),
    }
    if flagged:
        print(f"WARNING: G2 confounded: {flagged} never reached {TAKEOFF:.0%} nominal success; see takeoff_guard in g2_{algo}.json")
    in_off = [v["nominal"] for v in res["cells"].values() if not v["out_of_range"]]
    in_on = [v["dr"] for v in res["cells"].values() if not v["out_of_range"]]
    res["in_range_mean"] = {"nominal": float(np.mean(in_off)), "dr": float(np.mean(in_on))}
    res["nominal_cell"] = res["cells"][f"mu={rig.NOMINAL_FRICTION}|m=1.0"] if f"mu={rig.NOMINAL_FRICTION}|m=1.0" in res["cells"] else None
    print(json.dumps(res["preregistered"], indent=2))
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / f"g2_{algo}.json").write_text(json.dumps(res, indent=2))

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
    fig.savefig(FIG / f"g2_{algo}.png", dpi=150)


def normcheck(runs: list[Path]):
    """Obs dims whose running std is ~0 (clipped to 1e-6) in a run's checkpoints.

    Such dims were constant in every batch so far (e.g. cube pose before first
    contact); the first time they move, normalised inputs reach ~1e5 sigma.
    """
    import pickle

    sys.path.insert(0, str(Path(__file__).parent))
    import ppo  # noqa: F401  (unpickles our Normalizer)

    out = {}
    for run in runs:
        rows = []
        for ck in sorted(run.glob("ckpt_*.pkl"))[1:]:
            c = pickle.load(open(ck, "rb"))
            norm = c["params"]["brax"][0] if c["algo"] == "brax" else c["params"]["norm"]
            std = np.asarray(norm.std)
            rows.append({"epoch": c["epoch"], "dims_std_lt_1e-4": np.where(std < 1e-4)[0].tolist()})
        out[run.name] = rows
        first = rows[0]["dims_std_lt_1e-4"] if rows else None
        last = rows[-1]["dims_std_lt_1e-4"] if rows else None
        print(f"{run.name}: tiny-std dims at epoch 1 {first}; at last epoch {last}")
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "normcheck.json").write_text(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gate", choices=["g1", "g2", "normcheck"])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--algo", default="brax")
    a = p.parse_args()
    {"g1": lambda: g1(a.runs), "g2": lambda: g2(a.runs, a.algo), "normcheck": lambda: normcheck(a.runs)}[a.gate]()


if __name__ == "__main__":
    main()
