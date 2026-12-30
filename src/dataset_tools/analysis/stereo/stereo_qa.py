"""Module 5: Stereo frame selection, rectification, epipolar guide-line visuals, and diagnostics."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

from dataset_tools.analysis.stereo.calibration import RECTIFIER_REGISTRY
from dataset_tools.analysis.stereo.config import AuditConfig, AuditThresholds
from dataset_tools.analysis.stereo.models import (
    CalibrationReport,
    DiagnosticHint,
    Finding,
    Findings,
    FrameSampleQA,
    RectificationMetrics,
    StereoQAReport,
    VideoReport,
)
from dataset_tools.analysis.stereo.rectify_core import (
    AlignmentThresholds,
    alignment_metrics,
    apply_crop,
    build_rectification,
    common_valid_roi,
)
from dataset_tools.analysis.stereo.video import (
    FrameCache,
    candidate_indices,
    decode_frames_by_indices,
    split_stereo_frame,
)
from dataset_tools.common.discovery import DiscoveredAssets


def _to_opencv_extrinsics(calib: CalibrationReport) -> tuple[np.ndarray, np.ndarray]:
    """Convert calibration extrinsics to OpenCV stereoRectify (T_rl, in meters)."""
    assert calib.R is not None and calib.t is not None
    R = np.asarray(calib.R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(calib.t, dtype=np.float64).reshape(3, 1)
    if calib.translation_unit_assumed == "mm":
        t = t / 1000.0
    if calib.extrinsics_convention == "T_lr":
        R_rl = R.T
        t_rl = -R.T @ t
        return R_rl, t_rl
    return R, t


def _stereo_rectify(
    calib: CalibrationReport,
    img_size: tuple[int, int],
    R_rl: np.ndarray,
    t_rl: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, ...]:
    """Return (K1, D1, K2, D2, R1, R2, P1, P2) for the OpenCV rectification backends."""
    assert calib.left is not None and calib.right is not None
    K1 = np.asarray(calib.left.K, dtype=np.float64).reshape(3, 3)
    K2 = np.asarray(calib.right.K, dtype=np.float64).reshape(3, 3)
    D1 = np.asarray(calib.left.D, dtype=np.float64).reshape(-1, 1)
    D2 = np.asarray(calib.right.D, dtype=np.float64).reshape(-1, 1)
    w, h = img_size

    backend = calib.rectify_backend
    if backend == "opencv_pinhole":
        if len(D1) == 0:
            D1 = np.zeros((5, 1), dtype=np.float64)
        if len(D2) == 0:
            D2 = np.zeros((5, 1), dtype=np.float64)
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
            K1,
            D1,
            K2,
            D2,
            (w, h),
            R_rl,
            t_rl,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=alpha,
        )
        return K1, D1, K2, D2, R1, R2, P1, P2

    if backend == "opencv_fisheye":
        d1_4 = np.zeros((4, 1), dtype=np.float64)
        d2_4 = np.zeros((4, 1), dtype=np.float64)
        d1_4[: min(4, len(D1)), 0] = D1[: min(4, len(D1)), 0]
        d2_4[: min(4, len(D2)), 0] = D2[: min(4, len(D2)), 0]
        R1, R2, P1, P2, _ = cv2.fisheye.stereoRectify(
            K1,
            d1_4,
            K2,
            d2_4,
            (w, h),
            R_rl,
            t_rl,
            flags=cv2.CALIB_ZERO_DISPARITY,
            newImageSize=(w, h),
            balance=alpha,
            fov_scale=1.0,
        )
        return K1, d1_4, K2, d2_4, R1, R2, P1, P2

    raise RuntimeError(f"Unsupported rectification backend: {backend}")


def _rectify_map(
    backend: str | None, K: np.ndarray, D: np.ndarray, R: np.ndarray, P: np.ndarray,
    img_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    build = (
        cv2.fisheye.initUndistortRectifyMap if backend == "opencv_fisheye"
        else cv2.initUndistortRectifyMap
    )
    return build(K, D, R, P, img_size, cv2.CV_32FC1)


def _build_rectify_maps(
    calib: CalibrationReport,
    img_size: tuple[int, int],
    R_rl: np.ndarray,
    t_rl: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float | None]:
    w, h = img_size
    backend = calib.rectify_backend
    if backend in {"opencv_pinhole", "opencv_fisheye"}:
        K1, D1, K2, D2, R1, R2, P1, P2 = _stereo_rectify(calib, (w, h), R_rl, t_rl, alpha)
        m1_l, m2_l = _rectify_map(backend, K1, D1, R1, P1, (w, h))
        m1_r, m2_r = _rectify_map(backend, K2, D2, R2, P2, (w, h))
        return m1_l, m2_l, m1_r, m2_r, float(P2[0, 3])

    if backend and backend.startswith("plugin:"):
        key = backend.split(":", 1)[1]
        fn = RECTIFIER_REGISTRY[key]
        m1_l, m2_l, m1_r, m2_r = fn(calib, (w, h), alpha=alpha, R_rl=R_rl, t_rl=t_rl)
        return m1_l, m2_l, m1_r, m2_r, None

    raise RuntimeError(f"Unsupported rectification backend: {backend}")


def _align_thresholds(th: AuditThresholds) -> AlignmentThresholds:
    return AlignmentThresholds(
        min_matches=th.align_min_matches,
        min_cells=th.align_min_cells,
        p95_warn_px=th.align_p95_warn_px,
        p95_fail_px=th.align_p95_fail_px,
    )


def _crop_box_tuple(box: list[int] | tuple[int, ...] | None) -> tuple[int, int, int, int] | None:
    if box is None or len(box) != 4:
        return None
    return int(box[0]), int(box[1]), int(box[2]), int(box[3])


def _crop_pair(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    crop: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if crop is None:
        return left_bgr, right_bgr
    return apply_crop(left_bgr, crop), apply_crop(right_bgr, crop)


def _fill_alignment(
    metrics: RectificationMetrics,
    pts_l: np.ndarray,
    pts_r: np.ndarray,
    image_size: tuple[int, int],
    thresholds: AlignmentThresholds | None,
) -> None:
    align = alignment_metrics(pts_l, pts_r, image_size, thresholds)
    metrics.grid_coverage = align.grid_coverage
    metrics.alignment_verdict = align.verdict


def _escalate_verdict(metrics: RectificationMetrics, th: AuditThresholds) -> None:
    """Never report a better verdict than the median epipolar thresholds imply."""
    median = metrics.epipolar_err_median_px
    if median is None or metrics.alignment_verdict not in {"pass", "warn"}:
        return
    if median > th.epipolar_fail_px:
        metrics.alignment_verdict = "fail"
    elif median > th.epipolar_warn_px:
        metrics.alignment_verdict = "warn"


def _rectify_pair(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    calib: CalibrationReport,
    R_rl: np.ndarray,
    t_rl: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    rect_l, rect_r, p2_tx, _maps = _rectify_pair_maps(left_bgr, right_bgr, calib, R_rl, t_rl, alpha)
    return rect_l, rect_r, p2_tx


def _rectify_pair_maps(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    calib: CalibrationReport,
    R_rl: np.ndarray,
    t_rl: np.ndarray,
    alpha: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    float | None,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    h, w = left_bgr.shape[:2]
    result = build_rectification(calib, (w, h), alpha, R_rl=R_rl, t_rl=t_rl)
    if result.maps is None:
        raise RuntimeError(f"校正后端 {result.backend} 未生成重映射表")
    m1_l, m2_l, m1_r, m2_r = result.maps
    p2_tx = float(result.P2[0, 3]) if result.P2 is not None else None
    rect_l = cv2.remap(left_bgr, m1_l, m2_l, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rect_r = cv2.remap(right_bgr, m1_r, m2_r, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return rect_l, rect_r, p2_tx, result.maps


def _match_and_measure(
    rect_l: np.ndarray,
    rect_r: np.ndarray,
    alpha: float,
    p2_tx: float | None = None,
    image_size: tuple[int, int] | None = None,
    align_thresholds: AlignmentThresholds | None = None,
) -> tuple[RectificationMetrics, np.ndarray, np.ndarray]:
    """Extract sparse correspondences between rectified stereo pair and measure |dy| & disparity."""
    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

    pts_l = np.empty((0, 2), dtype=np.float32)
    pts_r = np.empty((0, 2), dtype=np.float32)

    # Try ORB first (fast), fall back to SIFT if too few matches
    for method in ("orb", "sift"):
        if method == "orb":
            det = cv2.ORB_create(nfeatures=2500)
            norm = cv2.NORM_HAMMING
        else:
            det = cv2.SIFT_create(nfeatures=2000)
            norm = cv2.NORM_L2
        kp1, des1 = det.detectAndCompute(gray_l, None)
        kp2, des2 = det.detectAndCompute(gray_r, None)
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            continue
        bf = cv2.BFMatcher(norm)
        knn = bf.knnMatch(des1, des2, k=2)
        good = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
        if len(good) >= 12 or method == "sift":
            pts_l = np.float32([kp1[m.queryIdx].pt for m in good])
            pts_r = np.float32([kp2[m.trainIdx].pt for m in good])
            if len(good) >= 12:
                break

    sign_ok = (p2_tx < 0.0) if p2_tx is not None else None
    p2_rounded = round(p2_tx, 3) if p2_tx is not None else None

    match_count = len(pts_l)
    size = image_size if image_size is not None else (rect_l.shape[1], rect_l.shape[0])
    if match_count < 8:
        metrics = RectificationMetrics(
            alpha=alpha,
            match_count=match_count,
            inlier_count=0,
            p2_tx_px=p2_rounded,
            rectified_baseline_sign_ok=sign_ok,
        )
        _fill_alignment(metrics, pts_l, pts_r, size, align_thresholds)
        return metrics, pts_l, pts_r

    _, mask = cv2.findFundamentalMat(pts_l, pts_r, cv2.FM_RANSAC, 3.0, 0.99)
    if mask is not None:
        inliers = mask.ravel().astype(bool)
        if int(inliers.sum()) >= 8:
            pts_l = pts_l[inliers]
            pts_r = pts_r[inliers]

    inlier_count = len(pts_l)
    dy = np.abs(pts_l[:, 1] - pts_r[:, 1])
    disp = pts_l[:, 0] - pts_r[:, 0]

    metrics = RectificationMetrics(
        alpha=alpha,
        match_count=match_count,
        inlier_count=inlier_count,
        epipolar_err_median_px=round(float(np.median(dy)), 3),
        epipolar_err_p95_px=round(float(np.percentile(dy, 95)), 3),
        epipolar_err_max_px=round(float(np.max(dy)), 3),
        positive_disparity_ratio=round(float(np.mean(disp > 0.0)), 4),
        disparity_min_px=round(float(np.min(disp)), 2),
        disparity_median_px=round(float(np.median(disp)), 2),
        disparity_max_px=round(float(np.max(disp)), 2),
        p2_tx_px=p2_rounded,
        rectified_baseline_sign_ok=sign_ok,
    )
    _fill_alignment(metrics, pts_l, pts_r, size, align_thresholds)
    return metrics, pts_l, pts_r


def _draw_epipolar_panel(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    title: str,
    step_px: int = 40,
    matches: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Create side-by-side stereo visualization with horizontal guide lines & optional match overlay."""
    h, w = left_bgr.shape[:2]
    header_h = 54
    canvas = np.zeros((h + header_h, w * 2, 3), dtype=np.uint8)
    canvas[:header_h, :] = (24, 28, 36)
    canvas[header_h:, :w] = left_bgr
    canvas[header_h:, w:] = right_bgr

    # Vertical center divider between left and right images
    cv2.line(canvas, (w, header_h), (w, header_h + h), (220, 220, 220), 2)
    cv2.line(canvas, (0, 30), (w * 2 - 1, 30), (50, 58, 72), 1)

    # Horizontal epipolar guide lines
    colors = [(255, 220, 0), (0, 230, 255)]  # BGR: cyan-blue and yellow
    for i, y in enumerate(range(step_px, h, step_px)):
        yc = header_h + y
        col = colors[i % len(colors)]
        cv2.line(canvas, (0, yc), (w * 2 - 1, yc), col, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"y={y}",
            (6, yc - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            col,
            1,
            cv2.LINE_AA,
        )

    # Optional sparse match overlay
    if matches is not None:
        pts_l, pts_r = matches
        n = len(pts_l)
        if n > 0:
            # Subsample evenly to max 60 lines for readability
            stride = max(1, n // 60)
            for idx in range(0, n, stride):
                xl, yl = float(pts_l[idx, 0]), float(pts_l[idx, 1])
                xr, yr = float(pts_r[idx, 0]), float(pts_r[idx, 1])
                disp = xl - xr
                dy = abs(yl - yr)
                if disp <= 0.0:
                    col = (68, 23, 255)  # Red: negative disparity
                elif dy > 2.0:
                    col = (0, 179, 255)  # Orange: epipolar error > 2px
                else:
                    col = (118, 230, 0)  # Green: good positive disparity & aligned
                p1 = (round(xl), round(yl) + header_h)
                p2 = (round(xr) + w, round(yr) + header_h)
                cv2.line(canvas, p1, p2, col, 1, cv2.LINE_AA)
                cv2.circle(canvas, p1, 3, col, -1, cv2.LINE_AA)
                cv2.circle(canvas, p2, 3, col, -1, cv2.LINE_AA)

    # Two-row header text: Row 1 = title, Row 2 = LEFT / RIGHT markers
    font_scale = 0.52 if w * 2 >= 900 else 0.42
    cv2.putText(
        canvas,
        title,
        (12, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "LEFT",
        (12, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (130, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "RIGHT",
        (w + 12, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (130, 255, 180),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _select_candidate_pairs(
    assets: DiscoveredAssets,
    video_report: VideoReport,
    config: AuditConfig,
    cache: FrameCache | None = None,
) -> list[tuple[int, np.ndarray, np.ndarray, str, float, float]]:
    """Select sharp, well-lit stereo frame pair(s) avoiding dark/blank frames."""
    if video_report.left is None or video_report.right is None:
        return []
    n_frames = min(video_report.left.frame_count, video_report.right.frame_count)
    if n_frames <= 0:
        return []

    idx_set = candidate_indices(n_frames, config)

    def load(path: Path) -> dict[int, np.ndarray]:
        # Unequal stream lengths change the candidate grid for the longer eye.
        frames = cache.pop(path, {}) if cache is not None else {}
        if not idx_set.issubset(frames):
            return decode_frames_by_indices(path, idx_set)
        return frames

    pairs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if video_report.layout in ("sbs", "tb") and assets.stereo_video is not None:
        decoded = load(assets.stereo_video)
        for i, frame in decoded.items():
            pairs[i] = split_stereo_frame(frame, video_report.layout)
    elif assets.left_video is not None and assets.right_video is not None:
        dec_l = load(assets.left_video)
        dec_r = load(assets.right_video)
        for i in sorted(idx_set):
            if i in dec_l and i in dec_r:
                pairs[i] = (dec_l[i], dec_r[i])

    scored: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []
    for i in sorted(pairs.keys()):
        l_bgr, r_bgr = pairs[i]
        gl = cv2.cvtColor(l_bgr, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(r_bgr, cv2.COLOR_BGR2GRAY)
        bright = float(0.5 * (gl.mean() + gr.mean()))
        blur = float(0.5 * (cv2.Laplacian(gl, cv2.CV_64F).var() + cv2.Laplacian(gr, cv2.CV_64F).var()))
        scored.append((i, l_bgr, r_bgr, blur, bright))

    if not scored:
        return []

    if config.frame_index is not None:
        i, l_bgr, r_bgr, blur, bright = scored[0]
        return [(i, l_bgr, r_bgr, f"user_specified (--frame {i})", blur, bright)]

    min_bright = config.thresholds.min_brightness
    lit = [s for s in scored if s[4] >= min_bright]
    pool = lit if lit else scored
    # Sort by sharpness descending; when requesting multiple samples, pick spread-out sharp frames
    pool_sorted = sorted(pool, key=lambda s: s[3], reverse=True)
    wanted = max(1, min(config.sample_count, len(pool_sorted)))
    selected = []
    min_gap = max(1, n_frames // (wanted * 2 + 1))
    for cand in pool_sorted:
        if all(abs(cand[0] - prev[0]) >= min_gap for prev in selected):
            selected.append(cand)
        if len(selected) >= wanted:
            break
    for cand in pool_sorted:
        if len(selected) >= wanted:
            break
        if all(cand[0] != prev[0] for prev in selected):
            selected.append(cand)

    reason = (
        f"auto_sharpest (Laplacian variance, filtered brightness >= {min_bright:.0f})"
        if lit
        else "auto_sharpest (all candidates dark; picked sharpest available)"
    )
    return [(i, l_bgr, r_bgr, reason, round(blur, 2), round(bright, 2)) for i, l_bgr, r_bgr, blur, bright in selected]


def _run_diagnostics(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    calib: CalibrationReport,
    R_rl: np.ndarray,
    t_rl: np.ndarray,
    primary_metrics: RectificationMetrics,
) -> list[DiagnosticHint]:
    """Test common stereo calibration pitfalls in memory when primary QA fails or warns."""
    hints: list[DiagnosticHint] = []
    base_err = primary_metrics.epipolar_err_median_px
    base_pos = primary_metrics.positive_disparity_ratio
    base_sign_ok = primary_metrics.rectified_baseline_sign_ok

    def _is_better(m: RectificationMetrics) -> bool:
        if m.inlier_count < 8 or m.epipolar_err_median_px is None or m.positive_disparity_ratio is None:
            return False
        if m.rectified_baseline_sign_ok is False:
            return False
        sign_fixed = (
            base_sign_ok is False
            and m.rectified_baseline_sign_ok is True
            and m.positive_disparity_ratio >= 0.85
            and m.epipolar_err_median_px <= 3.0
        )
        pos_improved = (
            base_pos is not None
            and base_pos < 0.80
            and m.positive_disparity_ratio >= 0.85
            and m.epipolar_err_median_px <= 3.0
        )
        err_improved = (
            base_err is not None
            and base_err > 1.5
            and m.epipolar_err_median_px < base_err * 0.6
            and m.epipolar_err_median_px <= 2.0
            and m.positive_disparity_ratio >= 0.80
        )
        return sign_fixed or pos_improved or err_improved

    candidates: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            "invert_extrinsics",
            "外参方向疑似为 T_lr 而非 T_rl（将 (R, t) 取逆后重校正）",
            left_bgr,
            right_bgr,
            R_rl.T,
            -R_rl.T @ t_rl,
        ),
        (
            "swap_left_right",
            "左右目视频文件疑似标反（互换左右图像后重校正）",
            right_bgr,
            left_bgr,
            R_rl,
            t_rl,
        ),
        (
            "negate_translation",
            "外参平移向量符号疑似取反（保持 R 不变、将 t 取反为 -t 后重校正）",
            left_bgr,
            right_bgr,
            R_rl,
            -t_rl,
        ),
    ]

    for hyp, desc, l_img, r_img, R_try, t_try in candidates:
        try:
            rl, rr, p2_tx = _rectify_pair(l_img, r_img, calib, R_try, t_try, alpha=0.0)
            m, _, _ = _match_and_measure(rl, rr, alpha=0.0, p2_tx=p2_tx)
            improved = _is_better(m)
            if improved:
                hints.append(
                    DiagnosticHint(
                        hypothesis=hyp,
                        description=(
                            f"{desc} -> P2[0,3]={m.p2_tx_px} (<0 正常)，"
                            f"正视差比例 {m.positive_disparity_ratio * 100:.1f}%，"
                            f"中位极线误差 |Δy|={m.epipolar_err_median_px:.2f} px。"
                        ),
                        epipolar_err_median_px=m.epipolar_err_median_px,
                        positive_disparity_ratio=m.positive_disparity_ratio,
                        improved=True,
                    )
                )
        except (cv2.error, ValueError, RuntimeError) as exc:
            logger.debug("Diagnostic hypothesis %s failed: %s", hyp, exc)
            continue

    return hints


def inspect_stereo_qa(
    assets: DiscoveredAssets,
    calib: CalibrationReport | None,
    video_report: VideoReport | None,
    output_dir: Path,
    config: AuditConfig,
    cache: FrameCache | None = None,
) -> tuple[StereoQAReport, list[Finding]]:
    """Sample frame(s), rectify with alpha=0 & alpha=1, render guide-line PNGs, and run diagnostics."""
    findings = Findings()
    report = StereoQAReport()
    th = config.thresholds

    if video_report is None or video_report.left is None or video_report.right is None:
        report.notes.append("缺少完整左右视频流，跳过双目抽帧与校正检查。")
        return report, findings

    selected = _select_candidate_pairs(assets, video_report, config, cache)
    if not selected:
        report.notes.append("无法从视频中解码出有效双目帧。")
        findings.warn("stereo_qa", "STEREO_QA_NO_FRAME", "未能解码出用于可视化检查的双目样本帧。")
        return report, findings

    output_dir.mkdir(parents=True, exist_ok=True)
    crop_box = _crop_box_tuple(video_report.center_crop_box)
    report.center_crop_box = list(crop_box) if crop_box is not None else None
    res_ok = video_report.resolution_matches_calib is not False or crop_box is not None
    can_rectify = bool(
        calib is not None
        and calib.rectifiable
        and calib.left is not None
        and calib.right is not None
        and calib.R is not None
        and calib.t is not None
        and res_ok
    )
    align_th = _align_thresholds(th)

    R_rl, t_rl = (
        _to_opencv_extrinsics(calib)
        if (can_rectify and calib is not None)
        else (np.eye(3), np.zeros((3, 1)))
    )

    samples: list[FrameSampleQA] = []
    for k, (fidx, left_bgr, right_bgr, reason, blur, bright) in enumerate(selected):
        suffix = "" if k == 0 else f"_f{fidx}"
        raw_panel = _draw_epipolar_panel(
            left_bgr,
            right_bgr,
            f"RAW STEREO | frame #{fidx} | blur={blur:.1f} bright={bright:.1f}",
            step_px=th.guide_line_step_px,
        )
        raw_path = output_dir / f"raw_pair{suffix}.png"
        cv2.imwrite(str(raw_path), raw_panel)

        sample = FrameSampleQA(
            frame_index=fidx,
            selection_reason=reason,
            blur_score=blur,
            mean_brightness=bright,
            raw_image_path=str(raw_path),
        )

        if can_rectify and calib is not None:
            try:
                crop_l, crop_r = _crop_pair(left_bgr, right_bgr, crop_box)
                rect0_l, rect0_r, p2_tx0, maps0 = _rectify_pair_maps(
                    crop_l, crop_r, calib, R_rl, t_rl, alpha=0.0
                )
                rect1_l, rect1_r, p2_tx1 = _rectify_pair(crop_l, crop_r, calib, R_rl, t_rl, alpha=1.0)
                img_size = (rect0_l.shape[1], rect0_l.shape[0])
                m0, pts0_l, pts0_r = _match_and_measure(
                    rect0_l, rect0_r, alpha=0.0, p2_tx=p2_tx0,
                    image_size=img_size, align_thresholds=align_th,
                )
                m1, _, _ = _match_and_measure(
                    rect1_l, rect1_r, alpha=1.0, p2_tx=p2_tx1,
                    image_size=(rect1_l.shape[1], rect1_l.shape[0]), align_thresholds=align_th,
                )
                for metrics in (m0, m1):
                    _escalate_verdict(metrics, th)
                if report.common_valid_roi is None:
                    report.common_valid_roi = list(common_valid_roi(maps0, img_size))

                p0 = output_dir / f"rect_alpha0{suffix}.png"
                p1 = output_dir / f"rect_alpha1{suffix}.png"
                pm = output_dir / f"rect_matches{suffix}.png"

                t0 = (
                    f"RECTIFIED (alpha=0 cropped) | frame #{fidx} | "
                    f"model={calib.camera_model}/{calib.distortion_model} B={calib.baseline_m:.4f}m"
                    if calib.baseline_m is not None
                    else f"RECTIFIED (alpha=0 cropped) | frame #{fidx}"
                )
                t1 = f"RECTIFIED (alpha=1 full FoV) | frame #{fidx}"
                if m0.epipolar_err_median_px is not None and m0.positive_disparity_ratio is not None:
                    tm = (
                        f"MATCHES (n={m0.inlier_count}) | median |dy|={m0.epipolar_err_median_px:.2f}px | "
                        f"pos_disp={m0.positive_disparity_ratio * 100:.1f}% | "
                        f"med_d={m0.disparity_median_px:+.1f}px"
                    )
                else:
                    tm = f"MATCHES (insufficient features: {m0.match_count}) | frame #{fidx}"

                cv2.imwrite(str(p0), _draw_epipolar_panel(rect0_l, rect0_r, t0, step_px=th.guide_line_step_px))
                cv2.imwrite(str(p1), _draw_epipolar_panel(rect1_l, rect1_r, t1, step_px=th.guide_line_step_px))
                cv2.imwrite(
                    str(pm),
                    _draw_epipolar_panel(
                        rect0_l,
                        rect0_r,
                        tm,
                        step_px=th.guide_line_step_px,
                        matches=(pts0_l, pts0_r),
                    ),
                )

                sample.metrics_alpha0 = m0
                sample.metrics_alpha1 = m1
                sample.rect_alpha0_path = str(p0)
                sample.rect_alpha1_path = str(p1)
                sample.rect_matches_path = str(pm)
            except (cv2.error, ValueError, RuntimeError) as exc:
                report.notes.append(f"第 {fidx} 帧双目校正失败: {exc}")
                findings.fail(
                    "stereo_qa", "STEREO_RECTIFY_ERROR",
                    f"执行双目校正失败 (frame #{fidx}): {exc}",
                )

        samples.append(sample)

    primary = samples[0]
    report.samples = samples
    report.selected_frame_index = primary.frame_index
    report.selection_reason = primary.selection_reason
    report.blur_score = primary.blur_score
    report.mean_brightness = primary.mean_brightness
    report.raw_image_path = primary.raw_image_path
    report.rect_alpha0_path = primary.rect_alpha0_path
    report.rect_alpha1_path = primary.rect_alpha1_path
    report.rect_matches_path = primary.rect_matches_path
    report.metrics_alpha0 = primary.metrics_alpha0
    report.metrics_alpha1 = primary.metrics_alpha1
    report.rectified = primary.rect_alpha0_path is not None
    if primary.metrics_alpha0 is not None:
        report.grid_coverage = primary.metrics_alpha0.grid_coverage
        report.alignment_verdict = primary.metrics_alpha0.alignment_verdict

    if not can_rectify:
        if calib is None:
            report.notes.append("无有效标定文件，仅导出原图水平辅助线对比图。")
        elif video_report.resolution_matches_calib is False and crop_box is None:
            report.notes.append("视频与标定分辨率不匹配，跳过校正，仅导出原图对比图。")
        elif not calib.rectifiable:
            report.notes.append(
                f"模型 {calib.camera_model}/{calib.distortion_model} 暂不支持直接校正，已导出原图对比图。"
            )
        return report, findings

    # Evaluate primary metrics & trigger automatic background diagnostics if needed
    m = primary.metrics_alpha0 or primary.metrics_alpha1
    need_diag = False
    if m is not None:
        if m.rectified_baseline_sign_ok is False:
            need_diag = True
            findings.fail(
                "stereo_qa", "STEREO_EXTRINSICS_SIGN_INVERTED",
                f"校正投影矩阵基线符号异常：P2[0,3]={m.p2_tx_px:+.2f} px >= 0（标准左->右 T_rl 应 < 0），"
                "将导致三角化深度 Z < 0；疑似外参方向写成了 T_lr 或平移符号取反。",
            )
        if m.inlier_count < 8:
            findings.warn(
                "stereo_qa", "STEREO_QA_LOW_FEATURES",
                f"样本帧 #{primary.frame_index} 有效特征匹配过少（{m.inlier_count} 对），"
                "请肉眼检查辅助线或使用 --frame 指定纹理更丰富的帧。",
            )
        else:
            if m.epipolar_err_median_px is not None:
                if m.epipolar_err_median_px > th.epipolar_fail_px:
                    need_diag = True
                    findings.fail(
                        "stereo_qa", "STEREO_EPIPOLAR_ERROR_HIGH",
                        f"校正后极线垂直误差过大：median |Δy|={m.epipolar_err_median_px:.2f} px，"
                        f"p95={m.epipolar_err_p95_px:.2f} px（失败阈值 {th.epipolar_fail_px:.1f} px）。",
                    )
                elif m.epipolar_err_median_px > th.epipolar_warn_px:
                    need_diag = True
                    findings.warn(
                        "stereo_qa", "STEREO_EPIPOLAR_ERROR_WARN",
                        f"校正后极线垂直误差偏大：median |Δy|={m.epipolar_err_median_px:.2f} px，"
                        f"p95={m.epipolar_err_p95_px:.2f} px（告警阈值 {th.epipolar_warn_px:.1f} px）。",
                    )
            if m.positive_disparity_ratio is not None and m.positive_disparity_ratio < th.pos_disparity_fail_ratio:
                need_diag = True
                findings.fail(
                    "stereo_qa", "STEREO_DISPARITY_DIRECTION_INVALID",
                    f"正视差比例过低：{m.positive_disparity_ratio * 100:.1f}% "
                    f"（中位视差 {m.disparity_median_px:+.1f} px，要求 >= {th.pos_disparity_fail_ratio * 100:.0f}%），"
                    "疑似左右目视频标反或外参方向错误。",
                )
            median_epi_fired = any(
                f.code in {"STEREO_EPIPOLAR_ERROR_HIGH", "STEREO_EPIPOLAR_ERROR_WARN"}
                for f in findings
            )
            if m.alignment_verdict in {"warn", "fail"} and not median_epi_fired:
                p95 = m.epipolar_err_p95_px
                p95_txt = f"{p95:.2f}" if p95 is not None else "-"
                cover = m.grid_coverage if m.grid_coverage is not None else 0
                findings.warn(
                    "stereo_qa", "STEREO_ALIGNMENT_P95_WARN",
                    f"校正后极线垂直误差 P95 偏大：p95 |Δy|={p95_txt} px，"
                    f"4x3 网格覆盖 {cover}/12，判定为错位告警"
                    f"（P95 告警阈值 {th.align_p95_warn_px:.1f} px）。",
                    detail={
                        "epipolar_err_p95_px": p95,
                        "grid_coverage": m.grid_coverage,
                        "alignment_verdict": m.alignment_verdict,
                    },
                )

        if need_diag and calib is not None:
            _, left_bgr, right_bgr, _, _, _ = selected[0]
            crop_l, crop_r = _crop_pair(left_bgr, right_bgr, crop_box)
            hints = _run_diagnostics(crop_l, crop_r, calib, R_rl, t_rl, m)
            report.diagnostic_hints = hints
            for h in hints:
                findings.warn(
                    "stereo_qa", f"STEREO_DIAG_{h.hypothesis.upper()}",
                    f"【自动诊断提示】{h.description}",
                )

    return report, findings
