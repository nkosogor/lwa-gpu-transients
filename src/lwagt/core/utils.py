"""Small process-level utilities."""

from __future__ import annotations

import ctypes
import logging
import sys

__all__ = ["disable_thp", "get_logger"]

_PR_SET_THP_DISABLE = 41


def disable_thp() -> bool:
    """Opt this process (and its children) out of transparent huge pages (Linux only).

    On some GPU nodes ``/sys/kernel/mm/transparent_hugepage/enabled`` is ``always`` with aggressive
    compaction. Every fresh page fault (large NumPy allocations, memmap reads, pinned-buffer fills)
    can then stall in compaction: 100 MB took 22 s on one node, against 0.3 s for 1 GB with THP
    disabled. Calling this once at start-up (before large allocations) avoids that.

    Returns
    -------
    bool
        True if the ``prctl(PR_SET_THP_DISABLE)`` call succeeded, False otherwise (non-Linux or
        unsupported kernel). Never raises.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None)
        return int(libc.prctl(_PR_SET_THP_DISABLE, 1, 0, 0, 0)) == 0
    except Exception:  # pragma: no cover - depends on the platform
        return False


def get_logger(name: str) -> logging.Logger:
    """Return a module logger (thin wrapper so every module uses the ``lwagt`` hierarchy)."""
    return logging.getLogger(name)
