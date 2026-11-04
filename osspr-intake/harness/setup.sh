#!/usr/bin/env bash
# CPU environment for the phase_match benchmark, from a clean checkout.
# Run from anywhere:
#   bash osspr-intake/harness/setup.sh
#
# Matches .github/workflows/checks.yml "Framework tests (native backend, CPU)":
# Python 3.12, the CPU torch wheel, and `pip install -e ".[dev]"`, plus the
# Mesa EGL libraries that job installs before importing a task. Ubuntu splits
# venv into python3-venv, which docs/AGENT_SETUP.md calls out.
#
# This repository does not use JAX (torch, MuJoCo, NVIDIA Warp). There is no
# XLA_PYTHON_CLIENT_PREALLOCATE / XLA_PYTHON_CLIENT_MEM_FRACTION /
# JAX_PLATFORMS setting to apply. The full pytest process is what exceeds
# 8 GiB: checks.yml records 13.6 GB for one process and 9.7 GB for
# test_swing_task.py plus test_replay.py together. The phase_match file is
# tests/test_gait_rewards.py. Measured on this machine with /usr/bin/time -v:
# 18 passed, maximum resident set size 638632 kB.
#
# The controller toolchain in docs/AGENT_SETUP.md section 2 (rustc, wasm,
# CycloneDDS) is not required to import or time phase_match. CI skips those
# tests when cargo is absent.

set -euo pipefail

cd "$(dirname "$0")/../.."

sudo apt-get update -qq
sudo apt-get install -y -qq python3.12-venv python3-pip libegl1 libegl-mesa0 libgl1-mesa-dri

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --disable-pip-version-check -U pip
python -m pip install --disable-pip-version-check torch torchvision \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install --disable-pip-version-check -e ".[dev]"

# mjlab sets MUJOCO_GL=egl on Linux, but tasks/jumper/common/constants.py
# imports mujoco before that setdefault runs. Export it for the native test.
# The bench pins these itself before importing torch.
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "phase_match native test:"
echo "  MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest tests/test_gait_rewards.py -q"
echo "phase_match bench:"
echo "  .venv/bin/python osspr-intake/harness/bench.py"
