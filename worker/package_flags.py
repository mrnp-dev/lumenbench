"""Make diffusers/transformers notice optional packages installed after they were imported.

Both libraries decide once, at import time, whether optional packages such as `gguf` or
`bitsandbytes` are available. The worker installs a model's runtime packages on demand, so
if another model already imported diffusers, a later `gguf` install stays invisible and
`from_single_file(...gguf)` fails with "Unable to load weights from checkpoint file".
"""

from __future__ import annotations

import importlib
import sys
from typing import Any


def _refresh_module_flags(mod: Any) -> list[str]:
    """Recompute `_<pkg>_available` / `_<pkg>_version` flags that are currently False."""
    probe = getattr(mod, "_is_package_available", None)
    if probe is None:
        return []
    refreshed: list[str] = []
    for attr in list(vars(mod)):
        if not (attr.startswith("_") and attr.endswith("_available")) or attr == "_is_package_available":
            continue
        if getattr(mod, attr) is not False:
            continue
        pkg = attr[1 : -len("_available")]
        try:
            result = probe(pkg)
        except Exception:
            continue
        available, version = result if isinstance(result, tuple) else (bool(result), None)
        if available:
            setattr(mod, attr, True)
            if version is not None and hasattr(mod, f"_{pkg}_version"):
                setattr(mod, f"_{pkg}_version", version)
            refreshed.append(pkg)
    return refreshed


def refresh_optional_package_flags() -> list[str]:
    """Call after installing packages at runtime. Returns the package names that flipped on."""
    importlib.invalidate_caches()
    refreshed: list[str] = []
    for name in ("diffusers.utils.import_utils", "transformers.utils.import_utils"):
        mod = sys.modules.get(name)
        if mod is None:
            continue  # not imported yet: it will see the new packages on first import
        refreshed.extend(_refresh_module_flags(mod))
        # Newer transformers caches `is_<pkg>_available()` results with lru_cache.
        for fn_name in dir(mod):
            fn = getattr(mod, fn_name, None)
            if fn_name.startswith("is_") and fn_name.endswith("_available") and hasattr(fn, "cache_clear"):
                fn.cache_clear()
    return refreshed
