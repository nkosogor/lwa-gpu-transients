"""Site configuration (data roots, calibration tables, scratch space).

Everything that depends on an installation lives in a YAML file passed on the command line
(``lwagt <command> --site site.yaml ...``) or via ``$LWAGT_SITE_CONFIG``; nothing site-specific is hard-coded in
the package. See ``configs/example.yaml`` for all keys. Paths may use ``~`` and ``$VARS``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, Union

__all__ = ["SiteConfig", "load_site_config"]


def _path(v: Any) -> Optional[Path]:
    if v in (None, ""):
        return None
    return Path(os.path.expandvars(os.path.expanduser(str(v))))


@dataclass
class SiteConfig:
    """Site-specific settings.

    Attributes
    ----------
    name
        Free-form site name.
    data_roots
        Named roots of input data, e.g. ``{"tbf": ..., "beams": ...}``.
    cal_tables
        Named calibration-table locations (e.g. ``{"bandpass": ..., "delays": ...}``).
    scratch
        Fast local scratch directory (intermediate products).
    output
        Directory for search products.
    kernel_cache
        Directory of the compiled-kernel cache (sets ``$LWAGT_KERNEL_CACHE`` when applied).
    gpus
        CUDA device indices to use.
    extra
        Any further keys (kept verbatim).
    """

    name: str = "example"
    data_roots: dict[str, Path] = field(default_factory=dict)
    cal_tables: dict[str, Path] = field(default_factory=dict)
    scratch: Optional[Path] = None
    output: Optional[Path] = None
    kernel_cache: Optional[Path] = None
    gpus: list[int] = field(default_factory=lambda: [0])
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SiteConfig:
        """Build from a parsed YAML mapping (unknown keys go to ``extra``)."""
        known = {f.name for f in fields(cls)} - {"extra"}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(
            name=str(d.get("name", "example")),
            data_roots={k: p for k, v in (d.get("data_roots") or {}).items() if (p := _path(v)) is not None},
            cal_tables={k: p for k, v in (d.get("cal_tables") or {}).items() if (p := _path(v)) is not None},
            scratch=_path(d.get("scratch")),
            output=_path(d.get("output")),
            kernel_cache=_path(d.get("kernel_cache")),
            gpus=[int(g) for g in (d.get("gpus") or [0])],
            extra=extra,
        )

    def apply(self) -> None:
        """Export settings that are read from the environment (kernel cache)."""
        if self.kernel_cache is not None:
            os.environ.setdefault("LWAGT_KERNEL_CACHE", str(self.kernel_cache))


def load_site_config(path: Union[str, os.PathLike, None] = None) -> SiteConfig:
    """Load a site YAML file (``path``, else ``$LWAGT_SITE_CONFIG``, else defaults)."""
    import yaml

    p = path or os.environ.get("LWAGT_SITE_CONFIG")
    if not p:
        return SiteConfig()
    with open(p) as fh:
        d = yaml.safe_load(fh) or {}
    if not isinstance(d, dict):
        raise ValueError(f"{p}: expected a mapping at the top level")
    return SiteConfig.from_dict(d)
