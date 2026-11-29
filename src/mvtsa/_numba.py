"""Optional numba acceleration.

The dynamic-programming kernels of mvtsa (DTW and its relatives, soft-DTW,
edit distances, alignment) are written in a restricted, loop-based Python
that numba compiles when it is installed (``pip install "mvtsa[fast]"``).
Without numba the same functions run as plain Python; results are identical,
only slower. Set the environment variable ``MVTSA_DISABLE_NUMBA=1`` to force
the pure Python path (used by the test-suite to check both).
"""

from __future__ import annotations

import os

__all__ = ["njit", "HAVE_NUMBA", "prange"]

HAVE_NUMBA = False
if os.environ.get("MVTSA_DISABLE_NUMBA", "0") not in ("1", "true", "True"):
    try:  # pragma: no cover - depends on the environment
        import numba as _nb

        HAVE_NUMBA = True
    except Exception:  # noqa: BLE001
        HAVE_NUMBA = False


def njit(*args, **kwargs):
    """``numba.njit(cache=True)`` if numba is available, else the identity."""
    if HAVE_NUMBA:  # pragma: no cover - depends on the environment
        kwargs.setdefault("cache", True)
        if args and callable(args[0]) and len(args) == 1 and not kwargs.get("_force_kw"):
            return _nb.njit(cache=True)(args[0])
        return _nb.njit(*args, **kwargs)
    if args and callable(args[0]):
        return args[0]

    def deco(f):
        return f

    return deco


if HAVE_NUMBA:  # pragma: no cover
    prange = _nb.prange
else:
    prange = range
