"""LeRobot dataset inspection and format conversion utilities (v2.1 <-> v3.0)."""

from dataset_tools.lerobot.convert_v2_to_v3 import convert_v21_to_v30
from dataset_tools.lerobot.convert_v3_to_v2 import convert_v30_to_v21
from dataset_tools.lerobot.inspect import inspect_lerobot_dataset
from dataset_tools.lerobot.pipeline import (
    CONVERTER_REGISTRY,
    convert_lerobot_batch,
    convert_lerobot_dataset,
    discover_lerobot_datasets,
    inspect_lerobot_batch,
)
from dataset_tools.lerobot.schema import (
    BatchConvertReport,
    BatchLeRobotInspectReport,
    ConvertConfig,
    ConvertReport,
    InspectConfig,
    LeRobotInspectReport,
    VideoSplitMode,
)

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
