"""LeRobot v2.1 <-> v3.0 conversion (`dtools lerobot convert`)."""

from dataset_tools.convert.lerobot.convert_v2_to_v3 import convert_v21_to_v30
from dataset_tools.convert.lerobot.convert_v3_to_v2 import convert_v30_to_v21
from dataset_tools.convert.lerobot.pipeline import (
    CONVERTER_REGISTRY,
    convert_lerobot_batch,
    convert_lerobot_dataset,
    discover_lerobot_datasets,
)
from dataset_tools.convert.lerobot.schema import ConvertConfig, VideoSplitMode

__all__ = [
    "CONVERTER_REGISTRY",
    "ConvertConfig",
    "VideoSplitMode",
    "convert_lerobot_batch",
    "convert_lerobot_dataset",
    "convert_v21_to_v30",
    "convert_v30_to_v21",
    "discover_lerobot_datasets",
]
