"""Component parity: each piece of ppo.py against a NumPy reference and Brax's own code."""

import sys
from typing import NamedTuple
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ppo  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")


def gae_numpy(r, v, boot, term, trunc, g, lam):
    T = r.shape[0]
    v_next = np.concatenate([v[1:], boot[None]])
    acc = np.zeros_like(boot)
    vs_minus_v = np.zeros_like(r)
    for t in reversed(range(T)):
        delta = (r[t] + g * (1 - term[t]) * v_next[t] - v[t]) * (1 - trunc[t])
        acc = delta + g * (1 - term[t]) * (1 - trunc[t]) * lam * acc
        vs_minus_v[t] = acc
    vs = vs_minus_v + v
    vs_next = np.concatenate([vs[1:], boot[None]])
    adv = (r + g * (1 - term) * vs_next - v) * (1 - trunc)
    return vs, adv


def _rand_traj(T=10, B=7, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(T, B)).astype(np.float32)
    v = rng.normal(size=(T, B)).astype(np.float32)
    boot = rng.normal(size=(B,)).astype(np.float32)
    term = (rng.random((T, B)) < 0.1).astype(np.float32)
    trunc = ((rng.random((T, B)) < 0.1) & (term == 0)).astype(np.float32)
    return r, v, boot, term, trunc


def test_gae_matches_numpy():
    r, v, boot, term, trunc = _rand_traj()
    vs, adv = ppo.gae(*map(jp.asarray, (r, v, boot, term, trunc)), 0.97, 0.95)
    vs_ref, adv_ref = gae_numpy(r, v, boot, term, trunc, 0.97, 0.95)
    np.testing.assert_allclose(vs, vs_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(adv, adv_ref, rtol=1e-5, atol=1e-5)


def test_gae_matches_brax():
    from brax.training.agents.ppo.losses import compute_gae

    r, v, boot, term, trunc = map(jp.asarray, _rand_traj(seed=1))
    ours = ppo.gae(r, v, boot, term, trunc, 0.97, 0.95)
    ref = compute_gae(truncation=trunc, termination=term, rewards=r, values=v, bootstrap_value=boot, lambda_=0.95, discount=0.97)
    for a, b in zip(ours, ref):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_distribution_matches_brax():
    from brax.training.distribution import NormalTanhDistribution

    d = NormalTanhDistribution(event_size=8)
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    logits = jax.random.normal(k1, (32, 16)) * 2
    raw = jax.random.normal(k2, (32, 8)) * 1.5
    np.testing.assert_allclose(ppo.log_prob(logits, raw), d.log_prob(logits, raw), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ppo.entropy(logits, k3), d.entropy(logits, k3), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(jp.tanh(ppo._split(logits)[0]), d.mode(logits), rtol=1e-6)


def test_normalizer_matches_brax():
    from brax.training.acme import specs
    from brax.training.acme import running_statistics as rs

    rng = np.random.default_rng(0)
    batches = [rng.normal(loc=3.0, scale=s, size=(256, 66)).astype(np.float32) for s in (0.5, 2.0, 1.0)]
    ours = ppo.norm_init(66)
    ref = rs.init_state(specs.Array((66,), jp.dtype("float32")))
    for b in batches:
        ours = ppo.norm_update(ours, jp.asarray(b))
        ref = rs.update(ref, jp.asarray(b))
    np.testing.assert_allclose(ours.mean, ref.mean, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ours.std, ref.std, rtol=1e-4, atol=1e-5)
    allb = np.concatenate(batches)
    np.testing.assert_allclose(ours.std, allb.std(0), rtol=1e-3)


def test_mlp_matches_brax_shapes_and_init_scale():
    from brax.training import networks

    sizes = [66, 32, 32, 32, 32, 16]
    ours = ppo.mlp_init(jax.random.PRNGKey(0), sizes)
    mod = networks.MLP(layer_sizes=sizes[1:], activation=jax.nn.swish)
    ref = mod.init(jax.random.PRNGKey(0), jp.zeros((1, 66)))["params"]
    ref_layers = [ref[f"hidden_{i}"] for i in range(len(sizes) - 1)]
    for o, r in zip(ours, ref_layers):
        assert o["w"].shape == r["kernel"].shape
        np.testing.assert_allclose(o["b"], 0.0)
        # same init family: lecun_uniform -> std = 1/sqrt(fan_in)
        assert abs(float(o["w"].std()) - float(r["kernel"].std())) < 0.25 * float(r["kernel"].std())
    # forward pass equivalence when weights are copied
    copied = [{"w": r["kernel"], "b": r["bias"]} for r in ref_layers]
    x = jax.random.normal(jax.random.PRNGKey(1), (5, 66))
    np.testing.assert_allclose(ppo.mlp_apply(copied, x), mod.apply({"params": ref}, x), rtol=1e-5, atol=1e-5)


def test_schedule_matches_reference_arithmetic():
    import rig

    s = rig.schedule()
    assert s["env_steps_per_train_step"] == 163_840
    assert s["unrolls_per_train_step"] == 8
    assert s["train_steps_per_epoch"] == 5
    assert s["n_epochs"] == 30
    assert s["total_env_steps"] == 24_576_000
    alt = dict(rig.PPO, num_evals=31, num_resets_per_eval=1)
    assert rig.schedule(alt)["total_env_steps"] == s["total_env_steps"]


class _NaNEnv:
    """Batched stub env: every 4th step env 0 diverges, as MJX does under DR:
    done=1 and the obs already swapped for the reset obs by the auto-reset
    wrapper, but the reward is NaN."""

    observation_size, action_size = 3, 2

    class S(NamedTuple):
        obs: jax.Array
        reward: jax.Array
        done: jax.Array
        info: dict

    def reset(self, keys):
        n = keys.shape[0]
        return self.S(jp.zeros((n, 3)), jp.zeros(n), jp.zeros(n), {"truncation": jp.zeros(n), "t": jp.zeros(n)})

    def step(self, s, a):
        t = s.info["t"] + 1
        blow = (jp.arange(a.shape[0]) == 0) & (t % 4 == 0)
        reward = jp.where(blow, jp.nan, -jp.sum(a**2, -1))
        obs = jp.where(blow[:, None], 0.0, s.obs + a.sum(-1, keepdims=True) * 0.1)
        return self.S(obs, reward, blow.astype(jp.float32), {"truncation": jp.zeros_like(t), "t": t})


def test_nonfinite_reward_does_not_poison_training():
    import rig

    cfg = dict(rig.PPO, num_envs=8, batch_size=8, num_minibatches=2, unroll_length=5, num_timesteps=8 * 5 * 2 * 3, num_evals=2, num_resets_per_eval=1, num_updates_per_batch=2)
    sched = rig.schedule(cfg)
    init, epoch, reset = ppo.make_trainer(_NaNEnv(), cfg, sched)
    ts = init(jax.random.PRNGKey(0))
    ts, _, m = epoch(ts, reset(jax.random.split(jax.random.PRNGKey(1), 8)), jax.random.PRNGKey(2))
    assert float(m["nonfinite_reward_frac"]) > 0, "stub should have produced NaN rewards"
    leaves = jax.tree_util.tree_leaves((ts.params, ts.norm))
    assert all(bool(jp.all(jp.isfinite(x))) for x in leaves)
    assert np.isfinite(float(m["total_loss"]))
