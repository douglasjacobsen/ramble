# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Core immutable types and value-freezing helpers for Ramble 2.0 Canonical IR.

Hard ADR-15 rule: stdlib-only imports. Zero third-party dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, TypeAlias, TypeVar

K = TypeVar("K", bound=str)
V = TypeVar("V")

JSONPrimitive: TypeAlias = str | int | float | bool | None
JSONValue: TypeAlias = JSONPrimitive | Sequence["JSONValue"] | Mapping[str, "JSONValue"]

IR_SCHEMA_VERSION: str = "2.0.0"


class FrozenMap(Mapping[K, V]):
    """Pure-stdlib deeply immutable, deterministically ordered, hashable string-keyed map."""

    __slots__ = ("_data", "_hash")

    _data: dict[str, Any]
    _hash: int | None

    def __init__(self, data: Mapping[K, V] | None = None) -> None:
        if data is None:
            items: dict[str, Any] = {}
        elif isinstance(data, FrozenMap):
            items = data._data
        else:
            # Sort keys at construction for deterministic iteration and hashing
            items = {
                str(k): freeze_value(v) for k, v in sorted(data.items(), key=lambda kv: str(kv[0]))
            }
        object.__setattr__(self, "_data", items)
        object.__setattr__(self, "_hash", None)

    def __getitem__(self, key: K) -> V:
        return self._data[key]  # type: ignore[no-any-return]

    def __iter__(self) -> Iterator[K]:
        it: Iterator[Any] = iter(self._data)
        return it

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        cached = self._hash
        if cached is None:
            cached = hash(tuple(self._data.items()))
            object.__setattr__(self, "_hash", cached)
        return cached

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FrozenMap):
            return self._data == other._data
        if isinstance(other, Mapping):
            return self._data == dict(other)
        return NotImplemented

    def __repr__(self) -> str:
        return f"FrozenMap({self._data!r})"

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("FrozenMap is immutable")

    def __delattr__(self, name: str) -> None:
        raise TypeError("FrozenMap is immutable")

    def to_dict(self) -> dict[str, Any]:
        """Return a mutable plain dict copy for JSON serialization."""
        return {k: unfreeze_value(v) for k, v in self._data.items()}


def check_finite_float(value: float, field_name: str = "float") -> float:
    """Ensure a float is finite and normalize -0.0 to 0.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a finite number, got {type(value).__name__}")
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        raise ValueError(f"Non-finite float {value!r} is forbidden in Canonical IR ({field_name})")
    return 0.0 if fval == 0.0 else fval


def freeze_value(value: Any) -> Any:
    """Recursively freeze arbitrary JSON-compatible Python values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Non-finite float {value!r} is forbidden in Canonical IR")
        return 0.0 if value == 0.0 else value  # Normalize -0.0 -> 0.0
    if isinstance(value, FrozenMap):
        return value
    if isinstance(value, Mapping):
        return FrozenMap(value)
    if isinstance(value, (list, tuple)):
        return tuple(freeze_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((freeze_value(v) for v in value), key=repr))
    return value  # Frozen IR dataclasses / Enums pass through unchanged


def freeze_extensions(
    extensions: Mapping[str, Mapping[str, JSONValue]] | None,
) -> FrozenMap[str, FrozenMap[str, JSONValue]]:
    """Validate and freeze a reverse-DNS extensions mapping."""
    if not extensions:
        return FrozenMap()
    coerced: dict[str, FrozenMap[str, JSONValue]] = {}
    for ns, payload in extensions.items():
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"Extension namespace {ns!r} must map to an object/mapping, "
                f"got {type(payload).__name__}"
            )
        coerced[str(ns)] = FrozenMap(payload)
    return FrozenMap(coerced)


def unfreeze_value(value: Any) -> Any:
    """Convert FrozenMap/tuple/IR dataclasses back to plain dict/list for JSON serialization."""
    if isinstance(value, FrozenMap):
        return value.to_dict()
    if isinstance(value, tuple):
        return [unfreeze_value(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    return value
