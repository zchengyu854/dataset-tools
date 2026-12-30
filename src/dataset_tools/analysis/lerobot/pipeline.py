"""Batch orchestration for LeRobot dataset inspection."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from dataset_tools.analysis.lerobot.inspect import inspect_lerobot_dataset
from dataset_tools.common.findings import Findings, Severity
from dataset_tools.common.sampling import select_sample_indices
from dataset_tools.convert.lerobot.convert_io import (
    validate_inspect_output_path,
    write_json_atomic,
)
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
    out_path = validate_inspect_output_path(output_json, all_datasets)
    indices = select_sample_indices(
        len(all_datasets), cfg.sample_datasets, cfg.check_all_datasets
    )
    selected = [all_datasets[i] for i in indices]

    rows: list[BatchInspectRow] = []
    reports: list[LeRobotInspectReport] = []
    pass_c = warn_c = fail_c = 0

    for ds_dir in selected:
        try:
            rep = inspect_lerobot_dataset(ds_dir, config=cfg)
        except Exception as exc:  # noqa: BLE001
            resolved_ds = ds_dir.resolve()
            findings = Findings()
            findings.fail(
                "meta",
                "INSPECT_INTERNAL_ERROR",
                f"质检异常中止 ({type(exc).__name__}): {exc}",
                detail={"exception_type": type(exc).__name__, "dataset_path": str(resolved_ds)},
            )
            rep = LeRobotInspectReport(
                dataset_name=resolved_ds.name,
                dataset_path=str(resolved_ds),
                generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
                codebase_version="unknown",
                overall_status=Severity.FAIL,
                findings=findings,
            )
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

    if out_path is not None:
        write_json_atomic(out_path, batch_report.model_dump(mode="json"))

    return batch_report
