"""Master Single Source of Truth (SSOT) parameter package for TrotroCool-48."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spec.schema import DEFAULT_SPEC_PATH, SystemParams, load_system_params

__all__ = [
    "DEFAULT_SPEC_PATH",
    "SystemParams",
    "load_system_params",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from spec import schema

        return getattr(schema, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
