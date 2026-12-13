"""Detection (IoU @ 0.5 Precision/Recall/F1) and counting error metrics."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

Box = Tuple[int, int, int, int]


def compute_iou(box_a: Box, box_b: Box) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def match_detections(
    pred_boxes: Sequence[Box],
    pred_scores: Sequence[float],
    gt_boxes: Sequence[Box],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int]:
    """Greedy 1-to-1 matching of predicted boxes to ground-truth boxes at `iou_threshold`.

    Predictions are sorted by descending score before matching so higher-confidence
    detections claim ground-truth boxes first.
    Returns (true_positives, false_positives, false_negatives).
    """
    if not gt_boxes:
        return 0, len(pred_boxes), 0
    if not pred_boxes:
        return 0, 0, len(gt_boxes)

    order = sorted(range(len(pred_boxes)), key=lambda i: pred_scores[i], reverse=True)
    matched_gt = set()
    tp = 0
    fp = 0

    for idx in order:
        pbox = pred_boxes[idx]
        best_iou = 0.0
        best_gt = -1
        for g_idx, gbox in enumerate(gt_boxes):
            if g_idx in matched_gt:
                continue
            iou = compute_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_gt = g_idx
        if best_gt >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gt)
            tp += 1
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def compute_detection_metrics(
    image_ids: Iterable[str],
    preds_by_image: Dict[str, Tuple[List[Box], List[float]]],
    gt_by_image: Dict[str, List[Box]],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Aggregate TP/FP/FN, Precision, Recall, F1, and per-image MAE over `image_ids`."""
    total_tp = 0
    total_fp = 0
    total_fn = 0
    abs_count_errors: List[int] = []

    for img_id in image_ids:
        p_boxes, p_scores = preds_by_image.get(img_id, ([], []))
        g_boxes = gt_by_image[img_id]
        tp, fp, fn = match_detections(p_boxes, p_scores, g_boxes, iou_threshold=iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        abs_count_errors.append(abs(len(p_boxes) - len(g_boxes)))

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    mae = sum(abs_count_errors) / len(abs_count_errors) if abs_count_errors else 0.0

    return {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "count_mae": mae,
    }


def compute_counting_metrics(
    pred_counts: Sequence[int], true_counts: Sequence[int]
) -> Dict[str, float]:
    """Compute MAE, RMSE, Mean Bias Error (pred - true), exact match, and within-1 rate."""
    n = len(true_counts)
    if n == 0:
        raise ValueError("Cannot compute counting metrics on an empty dataset.")

    errors = [int(p) - int(t) for p, t in zip(pred_counts, true_counts)]
    abs_errors = [abs(e) for e in errors]
    sq_errors = [e * e for e in errors]

    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(sq_errors) / n)
    mbe = sum(errors) / n  # negative -> under-counting, positive -> over-counting
    exact_rate = sum(1 for ae in abs_errors if ae == 0) / n
    within_1_rate = sum(1 for ae in abs_errors if ae <= 1) / n
    mape = sum(abs(e) / max(1, t) for e, t in zip(errors, true_counts)) / n * 100.0

    return {
        "num_images": n,
        "total_true_faces": sum(true_counts),
        "total_pred_faces": sum(pred_counts),
        "mae": mae,
        "rmse": rmse,
        "mbe": mbe,
        "exact_match_rate": exact_rate,
        "within_1_rate": within_1_rate,
        "mape_pct": mape,
    }
