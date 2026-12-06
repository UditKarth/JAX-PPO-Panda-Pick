# Sourced by every script in scripts/. Not meant to be run directly.
set -euo pipefail

# Repo root, whatever directory the script was launched from.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# uv's installer puts the binary in ~/.local/bin (older versions: ~/.cargo/bin)
# and only adds it to PATH via ~/.bashrc / ~/.profile, which `bash script.sh`
# never reads. Add both locations here so scripts find uv either way.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# WSL2: a stale CUDA path in LD_LIBRARY_PATH makes JAX silently fall back to CPU.
unset LD_LIBRARY_PATH || true

PY="$REPO/.venv/bin/python"
RESULTS="$REPO/results"
mkdir -p "$RESULTS/logs"

need_venv() {
  [ -x "$PY" ] || { echo "No .venv found: run scripts/00_setup.sh first" >&2; exit 1; }
}

# run_logged <name> <cmd...>: run a command, tee its output to results/logs/<name>.log
run_logged() {
  local name="$1"; shift
  local log="$RESULTS/logs/${name}.log"
  echo ">>> $* (log: ${log#$REPO/})"
  "$@" 2>&1 | tee -a "$log"
}

# Copy the light, pullable artefacts of runs/ into results/runs/.
# Checkpoints per epoch stay in runs/ (too big for git); final.pkl is kept so a
# finished policy can be evaluated or rendered on another machine.
collect() {
  [ -d runs ] || return 0
  rsync -a --prune-empty-dirs \
    --include='*/' \
    --include='config.json' --include='metrics.jsonl' --include='final.pkl' \
    --include='summary.json' --include='eval_*/final/episodes.jsonl' \
    --include='*.gif' --include='*.png' \
    --exclude='*' \
    runs/ "$RESULTS/runs/"
  echo "collected run artefacts into ${RESULTS#$REPO/}/runs ($(du -sh "$RESULTS" | cut -f1) total in results/)"
}
