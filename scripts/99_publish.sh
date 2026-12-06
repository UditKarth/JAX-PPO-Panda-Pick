#!/usr/bin/env bash
# Commit results/ and push it, so it can be pulled on another machine.
#   bash scripts/99_publish.sh <label>      e.g. phase0
# Only results/ is staged. Code changes made on the GPU box are left alone, and the
# script refuses to run if any exist, so results always match a pushed commit.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
LABEL=${1:-results}

collect
if ! git diff --quiet HEAD -- . ':!results' || [ -n "$(git ls-files --others --exclude-standard -- . ':!results')" ]; then
  echo "Code outside results/ differs from the last commit. Results would not match a pushed commit:" >&2
  git status --short -- . ':!results' >&2
  exit 1
fi
git add results
if git diff --cached --quiet; then
  echo "nothing new in results/"
  exit 0
fi
git commit -q -m "results: $LABEL ($(hostname), code $(git rev-parse --short HEAD))"
git pull -q --rebase
git push -q
echo "pushed $(git rev-parse --short HEAD): $(git show --stat --oneline HEAD | tail -1)"
