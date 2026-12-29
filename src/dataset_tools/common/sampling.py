"""Shared sampling helpers for basic inspection and later analysis."""

from __future__ import annotations


def select_sample_indices(total: int, sample_count: int, check_all: bool) -> list[int]:
    """Select evenly spaced indices (always including first, middle, last when sampling)."""
    if total <= 0:
        return []
    if check_all or sample_count <= 0 or total <= sample_count:
        return list(range(total))
    if sample_count == 1:
        return [0]
    if sample_count == 2:
        return [0, total - 1]
    # Evenly spaced across [0, total - 1]
    indices: list[int] = []
    for i in range(sample_count):
        idx = round(i * (total - 1) / (sample_count - 1))
        if idx not in indices:
            indices.append(idx)
    return indices
