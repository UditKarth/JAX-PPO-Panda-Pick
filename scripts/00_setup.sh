#!/usr/bin/env bash
# One-time setup on the GPU box (WSL2 Ubuntu 22.04).   bash scripts/00_setup.sh
# Safe to re-run. Writes results/env.txt (GPU, versions, commit).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if ! command -v uv >/dev/null; then
  echo "uv not found; installing to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
command -v uv >/dev/null || { echo "uv still not on PATH (looked in ~/.local/bin and ~/.cargo/bin)" >&2; exit 1; }
echo "using $(command -v uv) ($(uv --version))"

uv sync --extra cuda

# System packages the scripts need. Not installed automatically (needs sudo).
missing=()
command -v rsync >/dev/null || missing+=(rsync)
command -v git >/dev/null || missing+=(git)
ldconfig -p 2>/dev/null | grep -q libOSMesa || missing+=(libosmesa6)
if [ ${#missing[@]} -gt 0 ]; then
  echo "MISSING system packages: ${missing[*]}"
  echo "  run: sudo apt-get update && sudo apt-get install -y ${missing[*]}"
  echo "  (libosmesa6 is only needed for GIF rendering; training and eval work without it)"
fi

run_logged setup "$PY" - <<'EOF'
import jax, rig
print("backend", jax.default_backend(), jax.devices())
assert jax.default_backend() == "gpu", "JAX is not on the GPU (try: unset LD_LIBRARY_PATH; check nvidia-smi)"
env = rig.make_env()  # first call downloads MuJoCo Menagerie (~1 min)
print("env ok:", rig.ENV_NAME, "impl", env.mjx_model.impl, "rig", rig.rig_hash())
EOF

{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "commit: $(git rev-parse --short HEAD) $(git diff --quiet || echo '(dirty)')"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable"
  "$PY" -c "import importlib.metadata as m; print({p: m.version(p) for p in ['playground','brax','mujoco','mujoco-mjx','jax','jaxlib','flax','optax']})"
} | tee "$RESULTS/env.txt"

run_logged setup_tests "$PY" -m pytest -q tests
echo "setup OK. Next: bash scripts/01_phase0_reference.sh"
