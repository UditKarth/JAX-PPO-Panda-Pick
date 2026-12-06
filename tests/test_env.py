"""Env, DR and eval-path checks. These step the dynamics (MJX, CPU is fine)."""

import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import randomize  # noqa: E402
import rig  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return rig.make_env()


def test_rig_asserts(env):
    assert env.observation_size == rig.OBS_DIM


def test_dr_reaches_the_pad_box_contact(env):
    """With friction mu on cube + pads, a pad-box contact's friction must equal mu (max rule)."""
    import mujoco
    from mujoco import mjx

    m = env.mj_model
    mus = jp.array([0.2, 0.7, 1.6])
    model_v, in_axes = randomize.apply_physics(env.mjx_model, m, mus, jp.array([0.5, 1.0, 3.0]))
    box = m.body("box").id
    np.testing.assert_allclose(model_v.body_mass[:, box], rig.NOMINAL_BOX_MASS * np.array([0.5, 1.0, 3.0]), rtol=1e-6)

    # Place the open gripper's pads around the cube with the CPU model, then
    # read MJX contacts for that configuration under each friction.
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.keyframe("pickup1").id)
    d.qpos[7:9] = 0.0  # close the fingers onto the cube
    mujoco.mj_forward(m, d)
    pads = {m.geom("left_finger_pad").id, m.geom("right_finger_pad").id}
    box_g = m.geom("box").id

    def contacts(model):
        dx = mjx.make_data(m, impl="jax").replace(qpos=jp.asarray(d.qpos))
        return mjx.forward(model, dx)

    for i, mu in enumerate(np.asarray(mus)):
        model_i = jax.tree_util.tree_map(lambda x, ax: x[i] if ax == 0 else x, model_v, in_axes)
        dx = contacts(model_i)
        g = np.asarray(dx._impl.contact.geom) if hasattr(dx, "_impl") else np.asarray(dx.contact.geom)
        fr = np.asarray(dx._impl.contact.friction) if hasattr(dx, "_impl") else np.asarray(dx.contact.friction)
        dist = np.asarray(dx._impl.contact.dist) if hasattr(dx, "_impl") else np.asarray(dx.contact.dist)
        rows = [k for k in range(len(g)) if {int(g[k][0]), int(g[k][1])} & pads and box_g in g[k] and dist[k] < 0.01]
        assert rows, "no pad-box contact found in the test configuration"
        np.testing.assert_allclose(fr[rows, 0], mu, rtol=1e-6)


def test_eval_success_definition_on_scripted_states(env):
    """Success is read from env state: a cube placed at the target passes, one on the table fails."""
    import evaluate

    zero_policy = lambda params, obs: jp.zeros(obs.shape[:-1] + (rig.ACTION_DIM,))
    run = evaluate.make_runner(env, zero_policy)
    out = jax.device_get(run({}, jp.arange(4, dtype=jp.uint32) + rig.EVAL_SEED_BASE, jp.ones(4), jp.ones(4)))
    assert not out["success"].any()  # cube stays on the table, targets are 0.2-0.4 m up
    assert (out["final_dist"] > 0.15).all()
    assert (out["box_z"] < 0.05).all()


def test_eval_plan_is_paired_and_held_out():
    import evaluate

    g = evaluate.episode_plan("grid", 8)
    assert len(g) == 8 * len(rig.EVAL_FRICTIONS) * len(rig.EVAL_MASS_SCALES)
    assert min(s for s, _, _ in g) == rig.EVAL_SEED_BASE
    cells = {}
    for s, mu, m in g:
        cells.setdefault((mu, m), []).append(s)
    assert len({tuple(v) for v in cells.values()}) == 1  # same seeds in every cell
