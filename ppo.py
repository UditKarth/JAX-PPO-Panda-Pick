"""PPO from scratch in JAX, PureJaxRL-style: one jitted epoch of rollouts + updates.

Written to match Brax PPO (brax 0.14.2, agents/ppo) detail for detail, so a gap
against it measures this code rather than a different algorithm. Brax
components reproduced here, each tagged [B:file] for the diff checklist:

  - Tanh-squashed Gaussian, scale = softplus(x) + 1e-3; log-prob on pre-tanh
    actions with the tanh Jacobian; entropy estimated with one sample.  [distribution.py]
  - MLPs: lecun_uniform kernels, zero biases, swish, linear head.        [networks.py]
  - Running obs normaliser (Welford), updated on each batch BEFORE SGD;
    the stored behaviour log-probs used the previous stats.            [acme/running_statistics.py, train.py]
  - GAE with separate termination / truncation masks; a truncated step
    contributes no TD error; value target is the λ-return vs.           [losses.py compute_gae]
  - Loss = clipped surrogate (ε=0.3) + 0.5·0.5·MSE(vs, V) − c_ent·H,
    advantages normalised per minibatch, no grad clipping.             [losses.py compute_ppo_loss]
  - Rollout: batch_size·num_minibatches/num_envs sequential unrolls of
    `unroll_length` steps per training step; data laid out [env·unroll, T]
    and shuffled along that axis each epoch.                           [train.py training_step/sgd_step]
  - One deliberate deviation: a non-finite reward (MJX divergence, seen
    under domain randomization) is zeroed and counted; see env_step.
  - Auto-reset to a cached first state, and a full env reset after every
    epoch (the env wrapper is Playground's, shared with Brax).          [train.py main loop]

Only flat (non-dict) observations are supported, which is all PandaPickCube has.
"""

from __future__ import annotations

import time
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jp
import optax

# ----------------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------------


def mlp_init(key: jax.Array, sizes: list[int]) -> list[dict]:
    params = []
    for k, (n_in, n_out) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        lim = jp.sqrt(3.0 / n_in)  # lecun_uniform
        params.append({"w": jax.random.uniform(k, (n_in, n_out), minval=-lim, maxval=lim), "b": jp.zeros(n_out)})
    return params


def mlp_apply(params: list[dict], x: jax.Array) -> jax.Array:
    for layer in params[:-1]:
        x = jax.nn.swish(x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


# ----------------------------------------------------------------------------
# Observation normaliser (Welford, batch form)
# ----------------------------------------------------------------------------


class Normalizer(NamedTuple):
    count: jax.Array
    mean: jax.Array
    summed_var: jax.Array
    std: jax.Array


def norm_init(dim: int) -> Normalizer:
    return Normalizer(jp.zeros(()), jp.zeros(dim), jp.zeros(dim), jp.ones(dim))


def norm_update(s: Normalizer, x: jax.Array) -> Normalizer:
    x = x.reshape(-1, x.shape[-1])
    count = s.count + x.shape[0]
    d_old = x - s.mean
    mean = s.mean + d_old.sum(0) / count
    d_new = x - mean
    summed_var = jp.maximum(s.summed_var + (d_old * d_new).sum(0), 0.0)
    std = jp.clip(jp.sqrt(summed_var / count), 1e-6, 1e6)
    return Normalizer(count, mean, summed_var, std)


def normalize(s: Normalizer, x: jax.Array) -> jax.Array:
    return (x - s.mean) / s.std


# ----------------------------------------------------------------------------
# Tanh-Gaussian policy
# ----------------------------------------------------------------------------

MIN_STD = 1e-3
LOG2 = jp.log(2.0)


def _split(logits):
    loc, s = jp.split(logits, 2, axis=-1)
    return loc, jax.nn.softplus(s) + MIN_STD


def _tanh_logdet(raw):
    return 2.0 * (LOG2 - raw - jax.nn.softplus(-2.0 * raw))


def log_prob(logits, raw):
    loc, scale = _split(logits)
    lp = -0.5 * jp.square((raw - loc) / scale) - 0.5 * jp.log(2 * jp.pi) - jp.log(scale)
    return jp.sum(lp - _tanh_logdet(raw), axis=-1)


def entropy(logits, key):
    loc, scale = _split(logits)
    ent = 0.5 + 0.5 * jp.log(2 * jp.pi) + jp.log(scale)
    sample = loc + scale * jax.random.normal(key, loc.shape)
    return jp.sum(ent + _tanh_logdet(sample), axis=-1)


def deterministic_action(params: dict, obs: jax.Array) -> jax.Array:
    """Eval policy: tanh(mean). Same as Brax's `deterministic=True`."""
    logits = mlp_apply(params["policy"], normalize(params["norm"], obs))
    return jp.tanh(_split(logits)[0])


# ----------------------------------------------------------------------------
# GAE (time-major [T, B])
# ----------------------------------------------------------------------------


def gae(rewards, values, bootstrap_value, termination, truncation, gamma, lam):
    trunc_mask = 1.0 - truncation
    v_next = jp.concatenate([values[1:], bootstrap_value[None]], axis=0)
    deltas = (rewards + gamma * (1.0 - termination) * v_next - values) * trunc_mask

    def body(acc, xs):
        tm, d, term = xs
        acc = d + gamma * (1.0 - term) * tm * lam * acc
        return acc, acc

    _, vs_minus_v = jax.lax.scan(body, jp.zeros_like(bootstrap_value), (trunc_mask, deltas, termination), reverse=True)
    vs = vs_minus_v + values
    vs_next = jp.concatenate([vs[1:], bootstrap_value[None]], axis=0)
    adv = (rewards + gamma * (1.0 - termination) * vs_next - values) * trunc_mask
    return jax.lax.stop_gradient(vs), jax.lax.stop_gradient(adv)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------


class Transition(NamedTuple):
    obs: jax.Array
    raw_action: jax.Array
    log_prob: jax.Array
    reward: jax.Array
    discount: jax.Array
    truncation: jax.Array
    next_obs: jax.Array
    nonfinite: jax.Array  # 1.0 where the env returned a non-finite reward


class TrainState(NamedTuple):
    params: dict  # {"policy", "value"}
    opt_state: Any
    norm: Normalizer
    env_steps: jax.Array


def make_trainer(env, cfg: dict, sched: dict):
    """env: a Playground env already wrapped with wrap_for_brax_training (batched)."""
    obs_dim, act_dim = env.observation_size, env.action_size
    E, T = cfg["num_envs"], cfg["unroll_length"]
    U = sched["unrolls_per_train_step"]
    n_mb, n_epochs_sgd = cfg["num_minibatches"], cfg["num_updates_per_batch"]
    gamma, lam, eps = cfg["discounting"], cfg["gae_lambda"], cfg["clipping_epsilon"]
    ent_c, r_scale = cfg["entropy_cost"], cfg["reward_scaling"]
    use_norm = cfg["normalize_observations"]
    assert (U * E) % n_mb == 0 and U * E == cfg["batch_size"] * n_mb
    optimizer = optax.adam(cfg["learning_rate"])

    def init(key) -> TrainState:
        kp, kv = jax.random.split(key)
        params = {
            "policy": mlp_init(kp, [obs_dim, *cfg["policy_hidden"], 2 * act_dim]),
            "value": mlp_init(kv, [obs_dim, *cfg["value_hidden"], 1]),
        }
        return TrainState(params, optimizer.init(params), norm_init(obs_dim), jp.zeros((), jp.int64 if jax.config.x64_enabled else jp.int32))

    def policy_logits(params, norm, obs):
        return mlp_apply(params["policy"], normalize(norm, obs) if use_norm else obs)

    def value_fn(params, norm, obs):
        return mlp_apply(params["value"], normalize(norm, obs) if use_norm else obs)[..., 0]

    def env_step(carry, _):
        ts, env_state, key = carry
        key, k_act = jax.random.split(key)
        logits = policy_logits(ts.params, ts.norm, env_state.obs)
        loc, scale = _split(logits)
        raw = loc + scale * jax.random.normal(k_act, loc.shape)
        nstate = env.step(env_state, jp.tanh(raw))
        # Non-finite guard (deviation from Brax, which has none): when MJX
        # diverges, PandaPickCube sets done on NaN qpos/qvel and the auto-reset
        # wrapper swaps in the first state's data and obs, but the step's reward
        # stays NaN (jp.clip passes NaN). One NaN reward poisons GAE and then
        # every parameter. Count it, and treat the step as a termination with 0
        # reward. A no-op whenever rewards are finite (all of Phase 1).
        bad = ~jp.isfinite(nstate.reward)
        tr = Transition(
            obs=env_state.obs,
            raw_action=raw,
            log_prob=log_prob(logits, raw),
            reward=jp.where(bad, 0.0, nstate.reward),
            discount=1.0 - nstate.done,
            truncation=nstate.info["truncation"],
            next_obs=nstate.obs,
            nonfinite=bad.astype(jp.float32),
        )
        return (ts, nstate, key), tr

    def unroll(carry, _):
        ts, env_state, key = carry
        (ts, env_state, key), traj = jax.lax.scan(env_step, (ts, env_state, key), None, length=T)
        return (ts, env_state, key), traj  # traj: [T, E]

    def loss_fn(params, norm, mb: Transition, key):
        # mb leaves: [B, T, ...] -> time-major
        mb = jax.tree_util.tree_map(lambda x: jp.swapaxes(x, 0, 1), mb)
        logits = policy_logits(params, norm, mb.obs)
        values = value_fn(params, norm, mb.obs)
        bootstrap = value_fn(params, norm, mb.next_obs[-1])
        termination = (1.0 - mb.discount) * (1.0 - mb.truncation)
        vs, adv = gae(mb.reward * r_scale, values, bootstrap, termination, mb.truncation, gamma, lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        rho = jp.exp(log_prob(logits, mb.raw_action) - mb.log_prob)
        pg_loss = -jp.mean(jp.minimum(rho * adv, jp.clip(rho, 1 - eps, 1 + eps) * adv))
        v_loss = 0.5 * 0.5 * jp.mean(jp.square(vs - values))  # Brax: 0.5 * vf_coef(0.5)
        ent = jp.mean(entropy(logits, key))
        total = pg_loss + v_loss - ent_c * ent
        clipfrac = jp.mean(jp.abs(rho - 1.0) > eps)
        return total, {"total_loss": total, "policy_loss": pg_loss, "v_loss": v_loss, "entropy": ent, "clipfrac": clipfrac}

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def minibatch_step(carry, mb):
        params, opt_state, norm, key = carry
        key, k = jax.random.split(key)
        (_, m), g = grad_fn(params, norm, mb, k)
        upd, opt_state = optimizer.update(g, opt_state)
        return (optax.apply_updates(params, upd), opt_state, norm, key), m

    def sgd_epoch(carry, _, data):
        params, opt_state, norm, key = carry
        key, k_perm, k_mb = jax.random.split(key, 3)
        shuffled = jax.tree_util.tree_map(
            lambda x: jax.random.permutation(k_perm, x).reshape((n_mb, -1) + x.shape[1:]), data
        )
        (params, opt_state, _, _), m = jax.lax.scan(minibatch_step, (params, opt_state, norm, k_mb), shuffled)
        return (params, opt_state, norm, key), m

    def train_step(carry, _):
        ts, env_state, key = carry
        key, k_roll, k_sgd = jax.random.split(key, 3)
        (_, env_state, _), data = jax.lax.scan(unroll, (ts, env_state, k_roll), None, length=U)
        # [U, T, E, ...] -> [U, E, T, ...] -> [U*E, T, ...]
        data = jax.tree_util.tree_map(lambda x: jp.swapaxes(x, 1, 2), data)
        data = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), data)
        norm = norm_update(ts.norm, data.obs) if use_norm else ts.norm
        (params, opt_state, _, _), m = jax.lax.scan(
            lambda c, x: sgd_epoch(c, x, data), (ts.params, ts.opt_state, norm, k_sgd), None, length=n_epochs_sgd
        )
        ts = TrainState(params, opt_state, norm, ts.env_steps + sched["env_steps_per_train_step"])
        m = jax.tree_util.tree_map(jp.mean, m)
        m["reward_per_step"] = data.reward.mean()
        m["done_frac"] = 1.0 - data.discount.mean()
        m["truncation_frac"] = data.truncation.mean()
        m["nonfinite_reward_frac"] = data.nonfinite.mean()
        m["nonfinite_obs_frac"] = (~jp.isfinite(data.next_obs)).any(-1).mean()
        return (ts, env_state, key), m

    @jax.jit
    def epoch(ts, env_state, key):
        (ts, env_state, _), m = jax.lax.scan(train_step, (ts, env_state, key), None, length=sched["train_steps_per_epoch"])
        return ts, env_state, jax.tree_util.tree_map(jp.mean, m)

    reset = jax.jit(env.reset)
    return init, epoch, reset


def train(
    env,
    cfg: dict,
    sched: dict,
    seed: int,
    on_epoch: Callable[[int, int, dict, dict], None] | None = None,
):
    """Runs sched['n_epochs'] epochs with a full env reset after each (Brax's schedule).

    on_epoch(epoch_idx, env_steps, eval_params, metrics) is called after init and each epoch;
    eval_params = {"policy", "norm"} is what `deterministic_action` needs.
    Returns final eval_params and timing info.
    """
    init, epoch, reset = make_trainer(env, cfg, sched)
    key = jax.random.PRNGKey(seed)
    key, k_init, k_env = jax.random.split(key, 3)
    ts = init(k_init)
    env_state = reset(jax.random.split(k_env, cfg["num_envs"]))

    def eval_params(ts):
        return {"policy": ts.params["policy"], "norm": ts.norm}

    if on_epoch:
        on_epoch(0, 0, eval_params(ts), {})

    t_compile = None
    t_train = 0.0
    for i in range(sched["n_epochs"]):
        key, k_epoch, k_env = jax.random.split(key, 3)
        t0 = time.perf_counter()  # monotonic: WSL2 can step time.time() backwards
        ts, env_state, m = epoch(ts, env_state, k_epoch)
        jax.block_until_ready(m)
        dt = time.perf_counter() - t0
        if i == 0:
            t_compile = dt  # includes first execution; reported separately
        else:
            t_train += dt
        steps = sched["train_steps_per_epoch"] * sched["env_steps_per_train_step"]
        m = {k: float(v) for k, v in m.items()}
        m["epoch_seconds"] = dt
        m["sps"] = steps / dt
        env_state = reset(jax.random.split(k_env, cfg["num_envs"]))
        if on_epoch:
            on_epoch(i + 1, int(ts.env_steps), eval_params(ts), m)
    timing = {"first_epoch_seconds_incl_compile": t_compile, "train_seconds_excl_first_epoch": t_train}
    return eval_params(ts), timing
