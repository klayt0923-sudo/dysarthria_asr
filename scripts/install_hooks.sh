#!/usr/bin/env bash
# Install the DSR commit gate so it runs on *every* `git commit`.
#   bash scripts/install_hooks.sh
set -euo pipefail

cd "$(dirname "$0")/.."
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit 2>/dev/null || true

echo "[hooks] core.hooksPath -> .githooks"
echo "[hooks] pre-commit gate active: python scripts/guard_commit.py"
echo "[hooks] verify with:  git commit --dry-run   (or simply make a commit)"
