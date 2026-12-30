"""Dataset_Tools: Stereo video & multimodal dataset audit and cleaning utilities."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "RawDatasetInspectReport": ("dataset_tools.basic", "RawDatasetInspectReport"),
    "RawInspectConfig": ("dataset_tools.basic", "RawInspectConfig"),
    "inspect_raw_dataset": ("dataset_tools.basic", "inspect_raw_dataset"),
    "audit_batch": ("dataset_tools.analysis.stereo.pipeline", "audit_batch"),
    "audit_dataset": ("dataset_tools.analysis.stereo.pipeline", "audit_dataset"),
    "convert_lerobot_batch": ("dataset_tools.lerobot", "convert_lerobot_batch"),
    "convert_lerobot_dataset": ("dataset_tools.lerobot", "convert_lerobot_dataset"),
    "convert_v21_to_v30": ("dataset_tools.lerobot", "convert_v21_to_v30"),
    "convert_v30_to_v21": ("dataset_tools.lerobot", "convert_v30_to_v21"),
    "inspect_lerobot_batch": ("dataset_tools.lerobot", "inspect_lerobot_batch"),
    "inspect_lerobot_dataset": ("dataset_tools.lerobot", "inspect_lerobot_dataset"),
}

__all__ = [
    "RawDatasetInspectReport",
    "RawInspectConfig",
    "audit_batch",
    "audit_dataset",
    "convert_lerobot_batch",
    "convert_lerobot_dataset",
    "convert_v21_to_v30",
    "convert_v30_to_v21",
    "inspect_lerobot_batch",
    "inspect_lerobot_dataset",
    "inspect_raw_dataset",
]
__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value
