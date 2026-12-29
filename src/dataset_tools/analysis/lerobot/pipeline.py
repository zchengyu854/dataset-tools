"""Batch orchestration for LeRobot dataset inspection."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from dataset_tools.analysis.lerobot.inspect import inspect_lerobot_dataset
from dataset_tools.common.findings import Severity
from dataset_tools.common.sampling import select_sample_indices
from dataset_tools.convert.lerobot.pipeline import discover_lerobot_datasets
from dataset_tools.convert.lerobot.schema import (
    BatchInspectRow,
    BatchLeRobotInspectReport,
    InspectConfig,
    LeRobotInspectReport,
)


def inspect_lerobot_batch(
    parent_dir: str | Path,
    config: InspectConfig | None = None,
    output_json: str | Path | None = None,
) -> BatchLeRobotInspectReport:
    """Discover and inspect LeRobot datasets under `parent_dir` (sampling 3 by default)."""
    cfg = config or InspectConfig()
    root = Path(parent_dir).resolve()
    all_datasets = discover_lerobot_datasets(root)
    indices = select_sample_indices(
        len(all_datasets), cfg.sample_datasets, cfg.check_all_datasets
    )
    selected = [all_datasets[i] for i in indices]

    rows: list[BatchInspectRow] = []
    reports: list[LeRobotInspectReport] = []
    pass_c = warn_c = fail_c = 0

    for ds_dir in selected:
        rep = inspect_lerobot_dataset(ds_dir, config=cfg)
        reports.append(rep)
        if rep.overall_status == Severity.PASS:
            pass_c += 1
        elif rep.overall_status == Severity.WARN:
            warn_c += 1
        else:
            fail_c += 1

        warn_fail = [f.code for f in rep.findings if f.severity != Severity.PASS]
        rows.append(
            BatchInspectRow(
                dataset_name=rep.dataset_name,
                dataset_path=rep.dataset_path,
                codebase_version=rep.codebase_version,
                status=rep.overall_status,
                total_episodes=rep.total_episodes,
                total_frames=rep.total_frames,
                video_keys_count=len(rep.video_keys),
                sampled_episodes=len(rep.sampled_episode_indices),
                findings_summary=", ".join(warn_fail[:4]) if warn_fail else "OK",
            )
        )

    batch_report = BatchLeRobotInspectReport(
        root_path=str(root),
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        discovered_datasets=len(all_datasets),
        inspected_datasets=len(selected),
        checked_all_datasets=len(selected) == len(all_datasets),
        pass_count=pass_c,
        warn_count=warn_c,
        fail_count=fail_c,
        rows=rows,
        reports=reports,
    )

    if output_json is not None:
        out_path = Path(output_json).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(batch_report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return batch_report
