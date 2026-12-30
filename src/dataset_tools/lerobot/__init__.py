"""Public LeRobot facade over analysis and conversion packages."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "inspect_lerobot_dataset": ("dataset_tools.analysis.lerobot.inspect", "inspect_lerobot_dataset"),
    "inspect_lerobot_batch": ("dataset_tools.analysis.lerobot.pipeline", "inspect_lerobot_batch"),
    "convert_v21_to_v30": ("dataset_tools.convert.lerobot.convert_v2_to_v3", "convert_v21_to_v30"),
    "convert_v30_to_v21": ("dataset_tools.convert.lerobot.convert_v3_to_v2", "convert_v30_to_v21"),
    "CONVERTER_REGISTRY": ("dataset_tools.convert.lerobot.pipeline", "CONVERTER_REGISTRY"),
    "convert_lerobot_batch": ("dataset_tools.convert.lerobot.pipeline", "convert_lerobot_batch"),
    "convert_lerobot_dataset": ("dataset_tools.convert.lerobot.pipeline", "convert_lerobot_dataset"),
    "discover_lerobot_datasets": ("dataset_tools.convert.lerobot.pipeline", "discover_lerobot_datasets"),
    **dict.fromkeys(
        (
            "BatchConvertReport",
            "BatchLeRobotInspectReport",
            "ConvertConfig",
            "ConvertReport",
            "InspectConfig",
            "LeRobotInspectReport",
            "VideoSplitMode",
        ),
        ("dataset_tools.convert.lerobot.schema", ""),
    ),
}

__all__ = [
    "CONVERTER_REGISTRY",
    "BatchConvertReport",
    "BatchLeRobotInspectReport",
    "ConvertConfig",
    "ConvertReport",
    "InspectConfig",
    "LeRobotInspectReport",
    "VideoSplitMode",
    "convert_lerobot_batch",
    "convert_lerobot_dataset",
    "convert_v21_to_v30",
    "convert_v30_to_v21",
    "discover_lerobot_datasets",
    "inspect_lerobot_batch",
    "inspect_lerobot_dataset",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name or name)
    globals()[name] = value
    return value
