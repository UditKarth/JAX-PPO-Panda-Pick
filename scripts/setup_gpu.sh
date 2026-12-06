#!/usr/bin/env bash
# One-time setup on the 4090 box (WSL2 Ubuntu 22.04). Run from the repo root.
set -euo pipefail
unset LD_LIBRARY_PATH  # WSL2: a stale CUDA path makes JAX fall back to CPU
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra cuda
.venv/bin/python - <<'EOF'
import jax, rig
print("backend", jax.default_backend(), jax.devices())
assert jax.default_backend() == "gpu", "JAX is not on the GPU"
env = rig.make_env()
print("env ok:", rig.ENV_NAME, "impl", env.mjx_model.impl, "rig", rig.rig_hash())
EOF
.venv/bin/python -m pytest -q tests
