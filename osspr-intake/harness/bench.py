"""Deterministic timing of ``phase_match`` on a training-sized contact batch.

The shipped ``.env`` sets ``MJRL_NUM_ENVS=4096``, and ``contact_state`` returns a
``[num_envs, 6]`` float 0/1 tensor. ``tripod_phase_score`` calls ``phase_match``
with ``sigma=0.7`` and one of ``TRIPOD_A = (0, 3, 4)`` or ``TRIPOD_B``. This
times a single call on ``TRIPOD_A``. Both groups do the same arithmetic.

Each reported sample is the mean of ``INNER`` calls. The process prints the
median of those samples after a warmup. One thread, fixed inputs, no RNG.

``OMP_NUM_THREADS`` is set before torch is imported so the pool starts at one
thread. Those imports sit below that assignment and carry ``noqa: E402``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import time  # noqa: E402
import warnings  # noqa: E402
from typing import Callable  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

import torch  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

NUM_ENVS = 4096
N_LEGS = 6
SIGMA = 0.7
SWING = (0, 3, 4)  # tripod group A: LF, RM, LR
WARMUP = 10
REPEATS = 25
INNER = 400

PhaseMatch = Callable[[torch.Tensor, tuple[int, ...], float], torch.Tensor]

# Eight contact rows, tiled across the batch. Row 0 is a legal tripod-A phase
# (the swing legs airborne). The rest mix one-leg-off, standing, airborne and
# wrong pairs so the tensor looks like a rollout rather than a single pose.
_ROWS = (
    (0.0, 1.0, 1.0, 0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0, 1.0, 1.0, 0.0),
    (0.0, 1.0, 1.0, 0.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 1.0, 1.0, 1.0),
    (0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 0.0, 0.0, 1.0, 0.0),
)


def contact_batch() -> torch.Tensor:
    patterns = torch.tensor(_ROWS, dtype=torch.float32)
    index = torch.arange(NUM_ENVS) % patterns.shape[0]
    contact = patterns[index].contiguous()
    if contact.shape != (NUM_ENVS, N_LEGS):
        raise RuntimeError(f"unexpected contact shape {tuple(contact.shape)}")
    return contact


def check_scores(phase_match: PhaseMatch, contact: torch.Tensor) -> None:
    """The legal row scores full marks and an all-down row does not."""
    legal = float(phase_match(contact[:1], SWING, SIGMA))
    standing = float(phase_match(contact[3:4], SWING, SIGMA))
    if legal < 0.9:
        raise RuntimeError(f"legal tripod phase scored {legal}")
    if standing > 0.1:
        raise RuntimeError(f"standing phase scored {standing}")


def median_ms(phase_match: PhaseMatch, contact: torch.Tensor) -> tuple[float, float]:
    for _ in range(WARMUP):
        phase_match(contact, SWING, SIGMA)
    samples: list[float] = []
    last = phase_match(contact, SWING, SIGMA)
    for _ in range(REPEATS):
        started = time.perf_counter()
        for _ in range(INNER):
            last = phase_match(contact, SWING, SIGMA)
        elapsed_ms = (time.perf_counter() - started) * 1e3
        samples.append(elapsed_ms / INNER)
    samples.sort()
    median = samples[len(samples) // 2]
    return median, float(last.sum())


def main() -> None:
    from tasks.jumper.common.mdp.rewards import phase_match

    contact = contact_batch()
    check_scores(phase_match, contact)
    median, checksum = median_ms(phase_match, contact)
    print("function=phase_match")
    print(f"batch={NUM_ENVS}x{N_LEGS}")
    print(f"sigma={SIGMA}")
    print(f"swing={SWING}")
    print(f"warmup={WARMUP}")
    print(f"repeats={REPEATS}")
    print(f"inner={INNER}")
    print("threads=1")
    print(f"checksum={checksum:.6f}")
    print(f"median_ms={median:.6f}")


if __name__ == "__main__":
    main()
