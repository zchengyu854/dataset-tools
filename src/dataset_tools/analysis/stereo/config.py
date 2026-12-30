"""Configuration models, thresholds, and YAML/JSON profile loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from dataset_tools.analysis.stereo.rectify_core import (
    DEFAULT_MIN_CELLS,
    DEFAULT_MIN_MATCHES,
    DEFAULT_P95_FAIL_PX,
    DEFAULT_P95_WARN_PX,
)


class AuditThresholds(BaseModel):
    black_pixel_threshold: int = 12
    black_border_warn_px: int = 2
    black_border_row_ratio: float = 0.98
    black_border_samples: int = 16
    jump_multiplier: float = 1.5
    sync_warn_ms: float = 5.0
    frame_diff_fail: int = 5
    epipolar_warn_px: float = 1.0
    epipolar_fail_px: float = 3.0
    align_min_matches: int = DEFAULT_MIN_MATCHES
    align_min_cells: int = DEFAULT_MIN_CELLS
    align_p95_warn_px: float = DEFAULT_P95_WARN_PX
    align_p95_fail_px: float = DEFAULT_P95_FAIL_PX
    pos_disparity_fail_ratio: float = 0.80
    min_brightness: float = 15.0
    inventory_group_threshold: int = 50
    guide_line_step_px: int = 40


class DatasetProfile(BaseModel):
    """Optional reusable profile for recurring dataset layouts or vendor schemas."""

    name: str | None = None
    left_video: str | None = None
    right_video: str | None = None
    stereo_video: str | None = None
    stereo_layout: Literal["auto", "separate", "sbs", "tb"] = "auto"
    calib: str | None = None
    timestamps: str | None = None
    left_timestamps: str | None = None
    right_timestamps: str | None = None
    extrinsics_convention: Literal["auto", "T_rl", "T_lr"] = "auto"
    translation_unit: Literal["auto", "m", "mm"] = "auto"
    calib_mapping: dict[str, Any] = Field(default_factory=dict)
    thresholds: AuditThresholds = Field(default_factory=AuditThresholds)

    @classmethod
    def from_file(cls, path: Path) -> DatasetProfile:
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            data = json.loads(raw_text)
        else:
            data = yaml.safe_load(raw_text) or {}
        if not isinstance(data, dict):
            raise TypeError(f"Profile file must contain a mapping: {path}")
        return cls.model_validate(data)


class AuditConfig(BaseModel):
    """Runtime configuration combining profile defaults and CLI overrides."""

    profile: DatasetProfile = Field(default_factory=DatasetProfile)
    left_video: Path | None = None
    right_video: Path | None = None
    stereo_video: Path | None = None
    stereo_layout: Literal["auto", "separate", "sbs", "tb"] = "auto"
    calib_path: Path | None = None
    timestamps_path: Path | None = None
    left_timestamps_path: Path | None = None
    right_timestamps_path: Path | None = None
    extrinsics_convention: Literal["auto", "T_rl", "T_lr"] = "auto"
    translation_unit: Literal["auto", "m", "mm"] = "auto"
    frame_index: int | None = None
    sample_count: int = 1
    output_dir: Path | None = None
    save_pngs: bool = True
    thresholds: AuditThresholds = Field(default_factory=AuditThresholds)

    def effective_layout(self) -> Literal["auto", "separate", "sbs", "tb"]:
        if self.stereo_layout != "auto":
            return self.stereo_layout
        return self.profile.stereo_layout

    def effective_extrinsics_convention(self) -> Literal["auto", "T_rl", "T_lr"]:
        if self.extrinsics_convention != "auto":
            return self.extrinsics_convention
        return self.profile.extrinsics_convention

    def effective_translation_unit(self) -> Literal["auto", "m", "mm"]:
        if self.translation_unit != "auto":
            return self.translation_unit
        return self.profile.translation_unit
