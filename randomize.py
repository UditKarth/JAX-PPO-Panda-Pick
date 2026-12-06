"""Physics randomisation over a batched mjx.Model: cube mass and cube-finger friction.

Both functions return (batched_model, in_axes) in the form Playground's
BraxDomainRandomizationVmapWrapper expects, so training and evaluation share one
code path for "which physics does env slot i see".

Friction is written to the cube AND both finger pads (rig.FRICTION_GEOMS):
MuJoCo uses max(friction_a, friction_b) for a contact at equal priority, so
randomising the cube alone would be masked by the pads' nominal 1.0.

Mass scaling also scales the cube's inertia (fixed geometry, uniform density).
Derived constants such as body_invweight0 are left at their nominal values,
as Playground's own randomisers do.
"""

from __future__ import annotations

import jax
import jax.numpy as jp

import rig


def _ids(mj_model):
    geoms = jp.array([mj_model.geom(g).id for g in rig.FRICTION_GEOMS])
    box = mj_model.body("box").id
    return geoms, box


def apply_physics(mjx_model, mj_model, friction: jax.Array, mass_scale: jax.Array):
    """Batched model with friction[i], mass_scale[i] for env slot i."""
    geoms, box = _ids(mj_model)

    def one(mu, ms):
        gf = mjx_model.geom_friction.at[geoms, 0].set(mu)
        bm = mjx_model.body_mass.at[box].multiply(ms)
        bi = mjx_model.body_inertia.at[box].multiply(ms)
        return gf, bm, bi

    gf, bm, bi = jax.vmap(one)(friction, mass_scale)
    in_axes = jax.tree_util.tree_map(lambda _: None, mjx_model)
    in_axes = in_axes.tree_replace(
        {"geom_friction": 0, "body_mass": 0, "body_inertia": 0}
    )
    model_v = mjx_model.tree_replace(
        {"geom_friction": gf, "body_mass": bm, "body_inertia": bi}
    )
    return model_v, in_axes


def make_train_randomizer(mj_model):
    """randomization_fn(model, rng) for Brax/our PPO: uniform over the DR ranges."""

    def randomization_fn(mjx_model, rng):
        k1, k2 = jax.vmap(lambda k: jax.random.split(k, 2), out_axes=1)(rng)
        mu = jax.vmap(
            lambda k: jax.random.uniform(k, (), minval=rig.DR_FRICTION_RANGE[0], maxval=rig.DR_FRICTION_RANGE[1])
        )(k1)
        ms = jax.vmap(
            lambda k: jax.random.uniform(k, (), minval=rig.DR_MASS_SCALE_RANGE[0], maxval=rig.DR_MASS_SCALE_RANGE[1])
        )(k2)
        return apply_physics(mjx_model, mj_model, mu, ms)

    return randomization_fn


def make_fixed_randomizer(mj_model, friction, mass_scale):
    """randomization_fn for evaluation: env slot i gets the given (friction, mass)."""
    friction = jp.asarray(friction, dtype=jp.float32)
    mass_scale = jp.asarray(mass_scale, dtype=jp.float32)

    def randomization_fn(mjx_model):
        return apply_physics(mjx_model, mj_model, friction, mass_scale)

    return randomization_fn
