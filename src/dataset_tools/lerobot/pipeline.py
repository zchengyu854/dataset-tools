"""High-level orchestration pipeline for LeRobot format conversion and inspection."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from dataset_tools.lerobot.convert_io import assert_batch_path_plan, resolve_path
from dataset_tools.lerobot.convert_v2_to_v3 import convert_v21_to_v30
from dataset_tools.lerobot.convert_v3_to_v2 import convert_v30_to_v21, load_info
from dataset_tools.lerobot.schema import (
    LEROBOT_V21,
    LEROBOT_V30,
    BatchConvertReport,
    BatchConvertRow,
    BatchInspectRow,
    BatchLeRobotInspectReport,
    ConvertConfig,
    ConvertReport,
    InspectConfig,
    LeRobotInspectReport,
    select_sample_indices,
)
from dataset_tools.models import Severity

ConverterFn = Callable[[str | Path, str | Path | None, ConvertConfig | None], ConvertReport]

# Registry keyed by (source_version, target_version).
CONVERTER_REGISTRY: dict[tuple[str, str], ConverterFn] = {
    (LEROBOT_V30, LEROBOT_V21): convert_v30_to_v21,
    (LEROBOT_V21, LEROBOT_V30): convert_v21_to_v30,
}

_AUTO_TARGET_VERSION = {
    LEROBOT_V30: LEROBOT_V21,
    LEROBOT_V21: LEROBOT_V30,
}


def resolve_conversion_versions(
    detected_version: str,
    config: ConvertConfig,
    *,
    dataset_path: str | Path | None = None,
) -> tuple[str, str]:
    """Resolve `(from_version, to_version)` including `auto` defaults."""
    from_ver = detected_version if config.from_version == "auto" else config.from_version
    if from_ver != detected_version:
        location = f" at '{dataset_path}'" if dataset_path is not None else ""
        raise ValueError(
            f"Requested --from-version={from_ver}, but dataset{location} "
            f"has codebase_version='{detected_version}'"
        )

    if config.to_version == "auto":
        to_ver = _AUTO_TARGET_VERSION.get(from_ver)
        if to_ver is None:
            raise ValueError(
                f"Cannot auto-select target version for codebase_version='{from_ver}' "
                f"(supported: {LEROBOT_V21}, {LEROBOT_V30})"
            )
    else:
        to_ver = config.to_version

    if from_ver == to_ver:
        raise ValueError(
            f"Same-version conversion is unsupported: {from_ver} -> {to_ver}"
        )
    return from_ver, to_ver


def discover_lerobot_datasets(parent_dir: str | Path) -> list[Path]:
    """Recursively discover LeRobot dataset roots (directories containing `meta/info.json`)."""
    root = Path(parent_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root}")

    if (root / "meta" / "info.json").is_file():
        return [root]

    found: list[Path] = []

    def _walk(curr: Path) -> None:
        try:
            entries = sorted(curr.iterdir(), key=lambda p: p.name)
        except PermissionError:
            return
        for entry in entries:
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            if (entry / "meta" / "info.json").is_file():
                found.append(entry)
            else:
                _walk(entry)

    _walk(root)
    return found


def convert_lerobot_dataset(
    source_dir: str | Path,
    output_dir: str | Path | None = None,
    config: ConvertConfig | None = None,
) -> ConvertReport:
    """Convert a single LeRobot dataset according to `(from_version, to_version)`."""
    cfg = config or ConvertConfig()
    src = Path(source_dir).resolve()
    info = load_info(src)
    detected_version = str(info.get("codebase_version", "unknown"))

    from_ver, to_ver = resolve_conversion_versions(detected_version, cfg, dataset_path=src)

    key = (from_ver, to_ver)
    converter = CONVERTER_REGISTRY.get(key)
    if converter is None:
        supported = ", ".join(f"{s} -> {t}" for s, t in sorted(CONVERTER_REGISTRY))
        raise ValueError(
            f"Unsupported LeRobot conversion path: {from_ver} -> {to_ver} "
            f"(supported: {supported})"
        )

    resolved_cfg = cfg if cfg.to_version == to_ver else cfg.model_copy(update={"to_version": to_ver})
    return converter(src, output_dir, resolved_cfg)


def convert_lerobot_batch(
    parent_dir: str | Path,
    output_root: str | Path | None = None,
    config: ConvertConfig | None = None,
) -> BatchConvertReport:
    """Discover and convert all LeRobot datasets under `parent_dir`."""
    cfg = config or ConvertConfig()
    root = Path(parent_dir).resolve()
    datasets = discover_lerobot_datasets(root)

    out_base = Path(output_root).resolve() if output_root is not None else None
    planned: list[tuple[Path, Path]] = []
    for ds_dir in datasets:
        src = resolve_path(ds_dir)
        if out_base is not None:
            rel = src.relative_to(root) if src != root else Path(src.name)
            target_dir = resolve_path(out_base / rel)
        else:
            try:
                info = load_info(src)
                detected_version = str(info.get("codebase_version", "unknown"))
                _, resolved_to = resolve_conversion_versions(detected_version, cfg)
            except Exception:  # noqa: BLE001
                resolved_to = cfg.to_version if cfg.to_version != "auto" else "converted"
            target_dir = resolve_path(src.parent / f"{src.name}_{resolved_to}")
        planned.append((src, target_dir))

    assert_batch_path_plan(planned)
    if out_base is not None:
        out_base.mkdir(parents=True, exist_ok=True)

    rows: list[BatchConvertRow] = []
    reports: list[ConvertReport] = []
    pass_c = warn_c = fail_c = 0

    for ds_dir, target_dir in planned:
        try:
            rep = convert_lerobot_dataset(ds_dir, output_dir=target_dir, config=cfg)
            reports.append(rep)
            if rep.overall_status == Severity.PASS:
                pass_c += 1
            elif rep.overall_status == Severity.WARN:
                warn_c += 1
            else:
                fail_c += 1
            warn_fail = [f.code for f in rep.findings if f.severity != Severity.PASS]
            rows.append(
                BatchConvertRow(
                    dataset_name=rep.dataset_name,
                    source_path=rep.source_path,
                    output_path=rep.output_path,
                    status=rep.overall_status,
                    total_episodes=rep.total_episodes,
                    total_frames=rep.total_frames,
                    elapsed_s=rep.elapsed_s,
                    findings_summary=", ".join(warn_fail[:4]) if warn_fail else "OK",
                )
            )
        except Exception as exc:  # noqa: BLE001
            fail_c += 1
            rows.append(
                BatchConvertRow(
                    dataset_name=ds_dir.name,
                    source_path=str(ds_dir),
                    output_path=str(target_dir),
                    status=Severity.FAIL,
                    error=str(exc),
                    findings_summary=f"ERROR: {type(exc).__name__}",
                )
            )

    return BatchConvertReport(
        root_path=str(root),
        output_root=str(out_base) if out_base is not None else None,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        total_datasets=len(datasets),
        pass_count=pass_c,
        warn_count=warn_c,
        fail_count=fail_c,
        rows=rows,
        reports=reports,
    )


def inspect_lerobot_batch(
    parent_dir: str | Path,
    config: InspectConfig | None = None,
    output_json: str | Path | None = None,
) -> BatchLeRobotInspectReport:
    """Discover and inspect LeRobot datasets under `parent_dir` (sampling 3 by default)."""
    from dataset_tools.lerobot.inspect import inspect_lerobot_dataset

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
