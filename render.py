"""Render one evaluation episode of a checkpoint: MJX rollout, CPU MuJoCo replay to mp4.

  python render.py runs/brax_dr-off_s0/final.pkl --seed 100000 [--friction 1.0 --mass 1.0]

Replay sets qpos (plus mocap target) per control step in CPU MuJoCo and renders,
so no GL context touches the JAX process (WSL2's EGL is unreliable; on Linux
this defaults MUJOCO_GL=osmesa). Prints the episode's success so the video can
be checked against the metric.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import rig

rig.env_flags()

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import evaluate  # noqa: E402
import randomize  # noqa: E402


def rollout_qpos(env, policy, seed, friction, mass):
    from mujoco_playground._src.wrapper import BraxDomainRandomizationVmapWrapper

    fn = randomize.make_fixed_randomizer(env.mj_model, [friction], [mass])
    venv = BraxDomainRandomizationVmapWrapper(env, fn)

    @jax.jit
    def run(key):
        s = venv.reset(key[None])

        def step(s, _):
            s = venv.step(s, policy(s.obs))
            return s, s.data.qpos[0]

        s, qs = jax.lax.scan(step, s, None, length=rig.EPISODE_LENGTH)
        return qs, s.info["target_pos"][0], s.data.qpos[0]

    return jax.device_get(run(jax.random.PRNGKey(seed)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--seed", type=int, default=rig.EVAL_SEED_BASE)
    p.add_argument("--friction", type=float, default=rig.NOMINAL_FRICTION)
    p.add_argument("--mass", type=float, default=1.0)
    p.add_argument("--out", type=Path)
    p.add_argument("--frame-only", action="store_true", help="save one PNG (smoke check) instead of an mp4")
    a = p.parse_args()

    ck = pickle.load(open(a.ckpt, "rb"))
    env = rig.make_env()
    qs, target, _ = rollout_qpos(env, evaluate.make_policy(ck, env), a.seed, a.friction, a.mass)

    m = env.mj_model
    d = mujoco.MjData(m)
    mocap = m.body("mocap_target").mocapid[0]
    d.mocap_pos[mocap] = target
    renderer = mujoco.Renderer(m, height=360, width=480)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.55, 0.0, 0.15]
    cam.distance, cam.azimuth, cam.elevation = 1.7, 140, -20
    frames = []
    for q in qs[:: 1 if not a.frame_only else len(qs)]:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, cam)
        frames.append(renderer.render().copy())

    box = m.body("box").id
    d.qpos[:] = qs[-1]  # success is judged on the final state, whatever was rendered
    mujoco.mj_forward(m, d)
    dist = float(np.linalg.norm(d.xpos[box] - target))
    print(f"final dist {dist:.3f} m -> success={dist < rig.SUCCESS_TOL_M} (box z {d.xpos[box][2]:.3f})")
    out = a.out or a.ckpt.parent / f"{a.ckpt.stem}_seed{a.seed}_mu{a.friction}_m{a.mass}.{'png' if a.frame_only else 'mp4'}"
    import mediapy

    if a.frame_only:
        mediapy.write_image(out, frames[0])
    else:
        mediapy.write_video(out, frames, fps=int(round(1 / rig.CTRL_DT)))
    print("wrote", out)


if __name__ == "__main__":
    main()
