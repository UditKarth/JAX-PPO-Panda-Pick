"""Learning curves: every checkpoint of each run through evaluate.py (nominal plan), then plot.

  python curves.py runs/*_dr-off_s[012] --n 256

Success per checkpoint comes from the one eval path, not training reward.
Output: figures/curves.png and figures/curves.json.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args()
    rig.gpu_or_die(a.allow_cpu)
    env = rig.make_env()

    series = defaultdict(list)  # algo -> list of (steps[], success[])
    for run in a.runs:
        cfg = json.loads((run / "config.json").read_text())
        pts = []
        for ck in sorted(run.glob("ckpt_*.pkl")):
            cached = run / "eval_nominal" / ck.stem / "summary.json"
            if cached.exists() and json.loads(cached.read_text())["n_episodes"] == a.n:
                s = json.loads(cached.read_text())
            else:
                s = evaluate.evaluate(ck, "nominal", a.n, a.n, env=env)
            pts.append((s["env_steps"], s["success_rate"]))
        steps, succ = map(np.array, zip(*pts))
        series[cfg["algo"]].append({"run": run.name, "steps": steps.tolist(), "success": succ.tolist(), "timing": cfg.get("timing")})
        print(run.name, "final success", succ[-1])

    a.out.mkdir(exist_ok=True)
    (a.out / "curves.json").write_text(json.dumps(series, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for algo, runs in sorted(series.items()):
        steps = np.array(runs[0]["steps"]) / 1e6
        S = np.array([r["success"] for r in runs])
        ax.plot(steps, S.mean(0), label=f"{algo} (n={len(runs)} seeds)")
        ax.fill_between(steps, S.min(0), S.max(0), alpha=0.25)
    ax.set_xlabel("env steps (M)")
    ax.set_ylabel(f"success (final dist < {rig.SUCCESS_TOL_M} m), {a.n} held-out eps")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("PandaPickCube: our JAX PPO vs Brax PPO (min-max over seeds)")
    fig.tight_layout()
    fig.savefig(a.out / "curves.png", dpi=150)
    print("wrote", a.out / "curves.png")


if __name__ == "__main__":
    main()
