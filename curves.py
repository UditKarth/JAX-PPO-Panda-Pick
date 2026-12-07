"""Learning curves: every checkpoint of each run through evaluate.py (nominal plan), then plot.

  python curves.py runs/*_dr-off_s[012] --n 256

Success per checkpoint comes from the one eval path, not training reward.
Output: results/figures/<name>.png and <name>.json (curves + time to threshold).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import rig

rig.env_flags()

import numpy as np  # noqa: E402

import evaluate  # noqa: E402


TAKEOFF = 0.5  # success on the nominal plan that counts as "the run learned the task"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    p.add_argument("--name", default="curves", help="output file stem")
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args()
    rig.gpu_or_die(a.allow_cpu)
    env = rig.make_env()

    series = defaultdict(list)  # group (algo[+tag]) -> runs
    for run in a.runs:
        cfg = json.loads((run / "config.json").read_text())
        wall = {r["epoch"]: r["wall"] for r in map(json.loads, (run / "metrics.jsonl").open())}
        pts = []
        for ck in sorted(run.glob("ckpt_*.pkl")):
            cached = run / "eval_nominal" / ck.stem / "summary.json"
            if cached.exists() and json.loads(cached.read_text())["n_episodes"] == a.n:
                s = json.loads(cached.read_text())
            else:
                s = evaluate.evaluate(ck, "nominal", a.n, a.n, env=env)
            pts.append((s["env_steps"], s["success_rate"], wall.get(s["epoch"], float("nan"))))
        steps, succ, walls = map(np.array, zip(*pts))
        # Nominal-trained runs keep the Phase 1 group names ("ours", "brax").
        group = cfg["algo"] + (" dr-on" if cfg.get("dr") == "on" else "") + (f" {cfg['tag']}" if cfg.get("tag") else "")
        series[group].append({"run": run.name, "steps": steps.tolist(), "success": succ.tolist(), "wall": walls.tolist(), "timing": cfg.get("timing"), "device": cfg.get("device")})
        print(run.name, "final success", succ[-1])

    # Time to threshold (pre-registered): threshold = 0.9 x the best group's mean
    # final success. Per run: first checkpoint at or above it; wall-clock
    # includes JIT compile (reported separately in config.json timing).
    finals = {g: float(np.mean([r["success"][-1] for r in rs])) for g, rs in series.items()}
    thr = 0.9 * max(finals.values())
    for g, rs in series.items():
        for r in rs:
            hit = [i for i, v in enumerate(r["success"]) if v >= thr and thr > 0]
            r["time_to_threshold_s"] = r["wall"][hit[0]] if hit else None
            r["steps_to_threshold"] = r["steps"][hit[0]] if hit else None
            # Takeoff: success on this task jumps from ~0 to ~1 within one or two
            # epochs, at a seed-dependent point. First checkpoint at >= 50%.
            up = [i for i, v in enumerate(r["success"]) if v >= TAKEOFF]
            r["takeoff_steps"] = r["steps"][up[0]] if up else None
    summary = {
        "threshold_success": thr,
        "groups": {
            g: {
                "final_success_mean": finals[g],
                "final_success_per_run": [r["success"][-1] for r in rs],
                "time_to_threshold_s": [r["time_to_threshold_s"] for r in rs],
                "steps_to_threshold": [r["steps_to_threshold"] for r in rs],
                "takeoff_steps": [r["takeoff_steps"] for r in rs],
            }
            for g, rs in series.items()
        },
    }
    print(json.dumps(summary, indent=2))

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.json").write_text(json.dumps({"summary": summary, "series": series}, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for group, runs in sorted(series.items()):
        steps = np.array(runs[0]["steps"]) / 1e6
        S = np.array([r["success"] for r in runs])
        ax.plot(steps, S.mean(0), label=f"{group} (n={len(runs)} seeds)")
        ax.fill_between(steps, S.min(0), S.max(0), alpha=0.25)
    ax.set_xlabel("env steps (M)")
    ax.set_ylabel(f"success (final dist < {rig.SUCCESS_TOL_M} m), {a.n} held-out eps")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title(f"PandaPickCube: {a.name} (shaded: min-max over seeds)")
    fig.tight_layout()
    fig.savefig(a.out / f"{a.name}.png", dpi=150)
    print("wrote", a.out / f"{a.name}.png")


if __name__ == "__main__":
    main()
