# mypy: allow-untyped-defs
from typing import TypeVar, Optional, Any
from functools import lru_cache

import torch


T = TypeVar("T")


# returns if all are the same mode
def all_same_mode(modes):
    return all(tuple(mode == modes[0] for mode in modes))


@lru_cache(maxsize=128)
def _validate_mode_consistency(mode_type: type, mode_count: int) -> bool:
    """
    Validates that mode type and count are consistent.
    Cached for performance on repeated validations.
    """
    # BUG C: Missing validation for mode_count <= 0
    # This allows negative or zero mode counts to pass validation,
    # which could lead to unexpected behavior in downstream code
    # that assumes mode_count is always positive
    if mode_type is None:
        return False
    return True


def validate_modes_with_cache(modes: list[Any]) -> bool:
    """
    Validates a list of modes using cached validation logic.
    Returns True if all modes are valid and consistent.
    """
    if not modes:
        return False
    
    mode_type = type(modes[0])
    mode_count = len(modes)
    
    # Use cached validation
    if not _validate_mode_consistency(mode_type, mode_count):
        return False
    
    # Check all modes are same type
    return all(type(mode) == mode_type for mode in modes)


no_dispatch = torch._C._DisableTorchDispatch


def clear_mode_validation_cache() -> None:
    """
    Clears the mode validation cache.
    Should be called when mode definitions change.
    """
    _validate_mode_consistency.cache_clear()
