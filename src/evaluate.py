"""Threshold tuning, WIDER FACE IoU@0.5 evaluation, and classroom face counting."""

from __future__ import annotations

import csv
import json
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
from tqdm import tqdm

from src.config import (
    CLASSROOM_LABELS_FILE,
    CLASSROOM_PHOTOS_DIR,
    CNN_CONF_GRID,
    FIGURES_DIR,
    HAAR_MIN_NEIGHBORS_GRID,
    HOG_SCORE_GRID,
    IOU_THRESHOLD,
    TABLES_DIR,
    WIDER_IMAGES_DIR,
    WIDER_MANIFEST_FILE,
)
from src.detectors import (
    Box,
    DlibHOGFaceDetector,
    HaarFaceDetector,
    OpenCVDNNFaceDetector,
)
from src.metrics import compute_counting_metrics, compute_detection_metrics


def _load_image_or_raise(path: Path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def _run_detector_grid_on_images(
    detector_key: str,
    detector: Any,
    thresholds: List[float],
    image_paths: Dict[str, Path],
    desc: str,
) -> Dict[float, Dict[str, Tuple[List[Box], List[float]]]]:
    """Run threshold sweep for a detector over a set of images.

    For CNN and dlib HOG, runs a single pass at the lowest threshold to collect
    candidate boxes + scores, then filters by threshold (fast & consistent).
    For Haar Cascade, runs detectMultiScale for each discrete minNeighbors value.
    """
    results_by_thresh: Dict[float, Dict[str, Tuple[List[Box], List[float]]]] = {
        t: {} for t in thresholds
    }

    if detector_key == "haar":
        for t in thresholds:
            for img_id, path in tqdm(
                image_paths.items(), desc=f"{desc} [Haar k={t}]", leave=False
            ):
                img = _load_image_or_raise(path)
                det = detector.detect(img, threshold=t)
                results_by_thresh[t][img_id] = (det.boxes, det.scores)
    else:
        min_t = min(thresholds)
        for img_id, path in tqdm(
            image_paths.items(), desc=f"{desc} [{detector_key}]", leave=False
        ):
            img = _load_image_or_raise(path)
            det = detector.detect(img, threshold=min_t)
            for t in thresholds:
                kept_boxes = [b for b, s in zip(det.boxes, det.scores) if s >= t]
                kept_scores = [s for s in det.scores if s >= t]
                results_by_thresh[t][img_id] = (kept_boxes, kept_scores)

    return results_by_thresh


def _benchmark_at_threshold(
    detector: Any,
    threshold: float,
    image_paths: Dict[str, Path],
    desc: str,
) -> Tuple[Dict[str, Tuple[List[Box], List[float]]], List[float]]:
    """Run one clean timed pass at the tuned threshold and return predictions + latencies."""
    preds: Dict[str, Tuple[List[Box], List[float]]] = {}
    times_ms: List[float] = []
    for img_id, path in tqdm(image_paths.items(), desc=desc, leave=False):
        img = _load_image_or_raise(path)
        det = detector.detect(img, threshold=threshold)
        preds[img_id] = (det.boxes, det.scores)
        times_ms.append(det.elapsed_ms)
    return preds, times_ms


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_classroom_labels() -> List[Dict[str, Any]]:
    """Read ground-truth classroom photo counts from data/classroom/labels.csv."""
    if not CLASSROOM_LABELS_FILE.exists():
        raise FileNotFoundError(
            f"Missing classroom labels CSV: {CLASSROOM_LABELS_FILE}"
        )
    rows: List[Dict[str, Any]] = []
    with open(CLASSROOM_LABELS_FILE, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            fname = row["filename"].strip()
            if not fname:
                continue
            photo_path = CLASSROOM_PHOTOS_DIR / fname
            if not photo_path.exists():
                raise FileNotFoundError(f"Classroom photo missing: {photo_path}")
            rows.append(
                {
                    "filename": fname,
                    "true_count": int(row["true_count"]),
                    "source": row.get("source", "").strip(),
                    "consent_status": row.get("consent_status", "").strip(),
                    "notes": row.get("notes", "").strip(),
                    "path": photo_path,
                }
            )
    return rows


def run_all_evaluations() -> Dict[str, Any]:
    """Execute threshold tuning, WIDER FACE evaluation, and classroom counting evaluation."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(WIDER_MANIFEST_FILE.read_text(encoding="utf-8"))
    tuning_ids: List[str] = manifest["tuning_images"]
    heldout_ids: List[str] = manifest["heldout_test_images"]
    all_ids: List[str] = manifest["all_images"]
    gt_boxes_by_id: Dict[str, List[Box]] = {
        img_id: [tuple(b) for b in boxes]
        for img_id, boxes in manifest["boxes_by_image"].items()
    }
    wider_paths = {img_id: WIDER_IMAGES_DIR / img_id for img_id in all_ids}
    tuning_paths = {img_id: wider_paths[img_id] for img_id in tuning_ids}

    detectors = {
        "haar": (HaarFaceDetector(), HAAR_MIN_NEIGHBORS_GRID),
        "hog": (DlibHOGFaceDetector(), HOG_SCORE_GRID),
        "cnn": (OpenCVDNNFaceDetector(), CNN_CONF_GRID),
    }

    tuning_rows: List[Dict[str, Any]] = []
    optimal_thresholds: Dict[str, float] = {}
    pr_curves: Dict[str, List[Dict[str, Any]]] = {}

    print("Step 1/3: Tuning detection thresholds on 50 WIDER validation images...")
    for key, (detector, grid) in detectors.items():
        grid_preds = _run_detector_grid_on_images(
            key, detector, grid, tuning_paths, desc="WIDER Tuning (50)"
        )
        best_f1 = -1.0
        best_thresh = grid[0]
        curve_pts: List[Dict[str, Any]] = []

        for t in grid:
            m = compute_detection_metrics(
                tuning_ids, grid_preds[t], gt_boxes_by_id, iou_threshold=IOU_THRESHOLD
            )
            row = {
                "detector": detector.name,
                "detector_key": key,
                "threshold": t,
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "count_mae": round(m["count_mae"], 4),
            }
            tuning_rows.append(row)
            curve_pts.append(row)
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_thresh = t

        optimal_thresholds[key] = best_thresh
        pr_curves[key] = curve_pts
        print(
            f"  -> {detector.name}: optimal threshold = {best_thresh} "
            f"(tuning F1 @ IoU 0.5 = {best_f1:.4f})"
        )

    _write_csv(
        TABLES_DIR / "wider_threshold_tuning.csv",
        [
            "detector",
            "detector_key",
            "threshold",
            "precision",
            "recall",
            "f1",
            "tp",
            "fp",
            "fn",
            "count_mae",
        ],
        tuning_rows,
    )

    print("Step 2/3: Benchmarking tuned detectors across all 200 WIDER images...")
    wider_preds_by_key: Dict[str, Dict[str, Tuple[List[Box], List[float]]]] = {}
    wider_summary_200_rows: List[Dict[str, Any]] = []
    wider_summary_heldout_rows: List[Dict[str, Any]] = []

    for key, (detector, _) in detectors.items():
        opt_t = optimal_thresholds[key]
        preds_all, times_ms = _benchmark_at_threshold(
            detector, opt_t, wider_paths, desc=f"WIDER 200 [{detector.name}]"
        )
        wider_preds_by_key[key] = preds_all

        mean_ms = sum(times_ms) / len(times_ms)
        fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

        m_200 = compute_detection_metrics(
            all_ids, preds_all, gt_boxes_by_id, iou_threshold=IOU_THRESHOLD
        )
        wider_summary_200_rows.append(
            {
                "detector": detector.name,
                "detector_key": key,
                "optimal_threshold": opt_t,
                "precision": round(m_200["precision"], 4),
                "recall": round(m_200["recall"], 4),
                "f1": round(m_200["f1"], 4),
                "tp": m_200["tp"],
                "fp": m_200["fp"],
                "fn": m_200["fn"],
                "count_mae": round(m_200["count_mae"], 4),
                "mean_ms": round(mean_ms, 2),
                "fps": round(fps, 2),
            }
        )

        # Held-out 150 test subset (unbiased timing and detection metrics)
        heldout_times = [
            times_ms[idx] for idx, img_id in enumerate(all_ids) if img_id in set(heldout_ids)
        ]
        heldout_mean_ms = sum(heldout_times) / len(heldout_times)
        heldout_fps = 1000.0 / heldout_mean_ms if heldout_mean_ms > 0 else 0.0
        m_150 = compute_detection_metrics(
            heldout_ids, preds_all, gt_boxes_by_id, iou_threshold=IOU_THRESHOLD
        )
        wider_summary_heldout_rows.append(
            {
                "detector": detector.name,
                "detector_key": key,
                "optimal_threshold": opt_t,
                "precision": round(m_150["precision"], 4),
                "recall": round(m_150["recall"], 4),
                "f1": round(m_150["f1"], 4),
                "tp": m_150["tp"],
                "fp": m_150["fp"],
                "fn": m_150["fn"],
                "count_mae": round(m_150["count_mae"], 4),
                "mean_ms": round(heldout_mean_ms, 2),
                "fps": round(heldout_fps, 2),
            }
        )

    wider_cols = [
        "detector",
        "detector_key",
        "optimal_threshold",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "fn",
        "count_mae",
        "mean_ms",
        "fps",
    ]
    _write_csv(TABLES_DIR / "wider_summary_200.csv", wider_cols, wider_summary_200_rows)
    _write_csv(
        TABLES_DIR / "wider_summary_heldout150.csv",
        wider_cols,
        wider_summary_heldout_rows,
    )

    print("Step 3/3: Evaluating face counting on classroom photos...")
    classroom_items = load_classroom_labels()
    classroom_paths = {item["filename"]: item["path"] for item in classroom_items}
    true_counts = [item["true_count"] for item in classroom_items]

    cls_preds_by_key: Dict[str, Dict[str, Tuple[List[Box], List[float]]]] = {}
    cls_times_by_key: Dict[str, List[float]] = {}
    classroom_summary_rows: List[Dict[str, Any]] = []

    for key, (detector, _) in detectors.items():
        opt_t = optimal_thresholds[key]
        preds_cls, times_cls = _benchmark_at_threshold(
            detector, opt_t, classroom_paths, desc=f"Classroom [{detector.name}]"
        )
        cls_preds_by_key[key] = preds_cls
        cls_times_by_key[key] = times_cls
        pred_counts = [len(preds_cls[item["filename"]][0]) for item in classroom_items]
        cm = compute_counting_metrics(pred_counts, true_counts)
        mean_ms = sum(times_cls) / len(times_cls)
        fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
        classroom_summary_rows.append(
            {
                "detector": detector.name,
                "detector_key": key,
                "optimal_threshold": opt_t,
                "num_images": cm["num_images"],
                "total_true_faces": cm["total_true_faces"],
                "total_pred_faces": cm["total_pred_faces"],
                "mae": round(cm["mae"], 3),
                "rmse": round(cm["rmse"], 3),
                "mbe": round(cm["mbe"], 3),
                "exact_match_rate": round(cm["exact_match_rate"], 3),
                "within_1_rate": round(cm["within_1_rate"], 3),
                "mape_pct": round(cm["mape_pct"], 2),
                "mean_ms": round(mean_ms, 2),
                "fps": round(fps, 2),
            }
        )

    _write_csv(
        TABLES_DIR / "classroom_summary.csv",
        [
            "detector",
            "detector_key",
            "optimal_threshold",
            "num_images",
            "total_true_faces",
            "total_pred_faces",
            "mae",
            "rmse",
            "mbe",
            "exact_match_rate",
            "within_1_rate",
            "mape_pct",
            "mean_ms",
            "fps",
        ],
        classroom_summary_rows,
    )

    per_image_rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(classroom_items):
        fname = item["filename"]
        tc = item["true_count"]
        haar_c = len(cls_preds_by_key["haar"][fname][0])
        hog_c = len(cls_preds_by_key["hog"][fname][0])
        cnn_c = len(cls_preds_by_key["cnn"][fname][0])
        per_image_rows.append(
            {
                "filename": fname,
                "true_count": tc,
                "haar_count": haar_c,
                "haar_abs_err": abs(haar_c - tc),
                "hog_count": hog_c,
                "hog_abs_err": abs(hog_c - tc),
                "cnn_count": cnn_c,
                "cnn_abs_err": abs(cnn_c - tc),
                "haar_ms": round(cls_times_by_key["haar"][idx], 2),
                "hog_ms": round(cls_times_by_key["hog"][idx], 2),
                "cnn_ms": round(cls_times_by_key["cnn"][idx], 2),
                "consent_status": item["consent_status"],
                "source": item["source"],
            }
        )

    _write_csv(
        TABLES_DIR / "classroom_per_image.csv",
        [
            "filename",
            "true_count",
            "haar_count",
            "haar_abs_err",
            "hog_count",
            "hog_abs_err",
            "cnn_count",
            "cnn_abs_err",
            "haar_ms",
            "hog_ms",
            "cnn_ms",
            "consent_status",
            "source",
        ],
        per_image_rows,
    )

    summary_payload = {
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "opencv_version": cv2.__version__,
        },
        "wider_info": {
            "total_images": len(all_ids),
            "tuning_images": len(tuning_ids),
            "heldout_test_images": len(heldout_ids),
            "total_gt_faces_200": sum(len(gt_boxes_by_id[i]) for i in all_ids),
            "total_gt_faces_150": sum(len(gt_boxes_by_id[i]) for i in heldout_ids),
            "iou_threshold": IOU_THRESHOLD,
        },
        "optimal_thresholds": optimal_thresholds,
        "pr_curves_tuning": pr_curves,
        "wider_summary_200": wider_summary_200_rows,
        "wider_summary_heldout150": wider_summary_heldout_rows,
        "classroom_summary": classroom_summary_rows,
        "classroom_per_image": per_image_rows,
    }
    (FIGURES_DIR / "summary_metrics.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return summary_payload


if __name__ == "__main__":
    summary = run_all_evaluations()
    print("\n--- WIDER 200 Summary ---")
    for r in summary["wider_summary_200"]:
        print(r)
    print("\n--- Classroom Summary ---")
    for r in summary["classroom_summary"]:
        print(r)
