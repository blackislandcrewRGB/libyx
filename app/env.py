"""Environment-variable helpers for Libyx.

Centralises the LIBYX_* primary / EPYX_* legacy fallback pattern so every
call site gets consistent deprecation warnings when old names are still set.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

# Legacy names already warned about in this process. The docstring promised a
# one-time warning and the code warned on every call — most call sites resolve
# once (``storage.WORK_DIR`` is a module-level constant), so the old behaviour
# was a handful of duplicate lines per sidecar start rather than a flood, but a
# per-call warning is a poor signal either way: it says how often a helper is
# called, not that a variable is deprecated.
_WARNED: set[str] = set()


def read_env(primary: str, legacy: str) -> str | None:
    """Return the value of *primary* env var, falling back to *legacy*.

    If *legacy* is set and *primary* is not, emits a deprecation warning at
    WARNING level — **once per legacy name per process**, which is what the
    docstring always claimed. Returns ``None`` when neither is set.
    """
    v = os.environ.get(primary)
    if v is not None:
        return v
    v = os.environ.get(legacy)
    if v is not None and legacy not in _WARNED:
        _WARNED.add(legacy)
        logger.warning(
            "%s is deprecated; use %s instead. Will be removed in a future release.",
            legacy,
            primary,
        )
    return v
