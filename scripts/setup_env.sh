#!/usr/bin/env bash
# Create (or recreate) this repo's Python environment in .venv, from uv.lock.
#   scripts/setup_env.sh            # sim + sysid + real-arm tools
#   scripts/setup_env.sh --fresh    # delete .venv first and rebuild from scratch
# Needs uv (https://docs.astral.sh/uv/): curl -LsSf https://astral.sh/uv/install.sh | sh
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null || { echo "uv not found; install it: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
if [[ "${1:-}" == "--fresh" ]]; then rm -rf .venv; fi

uv python install "$(cat .python-version)"     # Python 3.12, managed by uv
uv sync --locked --extra real --extra sysid --extra viz

uv run python - <<'PY'
import sys, mujoco, numpy, scipy, matplotlib, yaml, rtde_control, rtde_receive
doc = rtde_control.RTDEControlInterface.directTorque.__doc__.splitlines()[0]
assert "friction_comp" in doc, f"unexpected ur_rtde directTorque: {doc}"
print(f"python {sys.version.split()[0]}, mujoco {mujoco.__version__}, ur_rtde directTorque OK")
PY
echo "environment ready: .venv  (run tools with: uv run python ...)"
