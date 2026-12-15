"""CPU thread orchestration for Numba and BLAS/OpenMP backends.

Coordinates `numba.set_num_threads` and `threadpoolctl.threadpool_limits` so
multi-core CPU servers do not oversubscribe threads or thrash across NUMA nodes.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

import numba
from threadpoolctl import threadpool_limits


def resolve_n_jobs(n_jobs: int | None = 16) -> int:
    """Resolve user-provided `n_jobs` into a safe positive thread count."""
    max_numba = int(numba.config.NUMBA_NUM_THREADS)
    cpu_count = os.cpu_count() or 1
    upper = max(1, min(max_numba, cpu_count))

    if n_jobs is None:
        return min(16, upper)
    n_jobs_int = int(n_jobs)
    if n_jobs_int <= 0:
        # Cap automatic all-cores mode at 64 to avoid cross-socket NUMA thrashing
        return min(64, upper)
    return max(1, min(n_jobs_int, upper))


@contextmanager
def scevan_threads(n_jobs: int | None = 16) -> Iterator[int]:
    """Context manager bounding both Numba and BLAS threadpools to `n_jobs`."""
    target = resolve_n_jobs(n_jobs)
    prev_numba = int(numba.get_num_threads())
    numba.set_num_threads(target)
    try:
        with threadpool_limits(limits=target):
            yield target
    finally:
        numba.set_num_threads(prev_numba)


@contextmanager
def blas_single_thread() -> Iterator[None]:
    """Limit BLAS libraries to 1 thread inside outer parallel loops."""
    with threadpool_limits(limits=1, user_api="blas"):
        yield
