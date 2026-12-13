"""Generate publication-quality figures and annotated detection comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    ANNOTATED_DIR,
    CLASSROOM_PHOTOS_DIR,
    FIGURES_DIR,
    WIDER_IMAGES_DIR,
    WIDER_MANIFEST_FILE,
)
from src.detectors import (
    DlibHOGFaceDetector,
    HaarFaceDetector,
    OpenCVDNNFaceDetector,
)

# Consistent color palette across all plots and overlays
PALETTE = {
    "haar": "#D97706",  # amber
    "hog": "#2563EB",   # royal blue
    "cnn": "#059669",   # emerald
    "gt": "#1F2937",    # slate charcoal
}
BGR_COLORS = {
    "haar": (6, 119, 217),
    "hog": (235, 99, 37),
    "cnn": (105, 150, 5),
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
        }
    )


def plot_threshold_tuning(summary: Dict[str, Any]) -> Path:
    """Plot Precision, Recall, and F1 across threshold sweeps for all 3 detectors."""
    _configure_matplotlib()
    pr_curves = summary["pr_curves_tuning"]
    opt_thresh = summary["optimal_thresholds"]

    specs = [
        ("haar", "Haar Cascade", "minNeighbors"),
        ("hog", "dlib HOG", "SVM Score Threshold"),
        ("cnn", "CNN (ResNet-10 SSD)", "Confidence Threshold"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharey=True)
    for ax, (key, title, xlabel) in zip(axes, specs):
        pts = pr_curves[key]
        xs = [p["threshold"] for p in pts]
        precs = [p["precision"] for p in pts]
        recalls = [p["recall"] for p in pts]
        f1s = [p["f1"] for p in pts]
        opt_x = opt_thresh[key]
        opt_f1 = max(f1s)

        ax.plot(xs, precs, marker="o", ms=4.5, lw=1.8, color="#2563EB", label="Precision")
        ax.plot(xs, recalls, marker="s", ms=4.5, lw=1.8, color="#DC2626", label="Recall")
        ax.plot(xs, f1s, marker="^", ms=5.0, lw=2.2, color="#059669", label="F1-Score")
        ax.axvline(opt_x, color="#111827", linestyle="--", lw=1.2)
        ax.scatter([opt_x], [opt_f1], s=55, color="#059669", edgecolors="#111827", zorder=5)

        x_span = max(xs) - min(xs)
        text_x = opt_x + 0.14 * x_span if opt_x <= min(xs) + 0.5 * x_span else opt_x - 0.35 * x_span
        text_y = min(0.62, opt_f1 + 0.14) if key != "hog" else opt_f1 + 0.14
        ax.annotate(
            f"Best: t*={opt_x}\nF1={opt_f1:.3f}",
            xy=(opt_x, opt_f1),
            xytext=(text_x, text_y),
            fontsize=8,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#374151", lw=0.9),
            bbox=dict(boxstyle="round,pad=0.25", fc="#F9FAFB", ec="#9CA3AF", lw=0.8),
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.0, 1.06)

    axes[0].set_ylabel("Score at IoU >= 0.50")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=True,
        fontsize=8.8,
    )
    fig.suptitle(
        "Threshold Tuning on WIDER FACE Validation Subset (50 Tuning Images)",
        fontsize=11.5,
        fontweight="bold",
        y=1.00,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out_path = FIGURES_DIR / "fig1_threshold_tuning.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_wider_pr_and_speed(summary: Dict[str, Any]) -> Path:
    """Plot WIDER Precision-Recall curves alongside IoU@0.5 metrics and speed."""
    _configure_matplotlib()
    pr_curves = summary["pr_curves_tuning"]
    wider_200 = {r["detector_key"]: r for r in summary["wider_summary_200"]}

    fig, (ax_pr, ax_spd) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    labels = {
        "haar": "Haar Cascade",
        "hog": "dlib HOG",
        "cnn": "CNN (ResNet-10 SSD)",
    }

    # Left: PR curve across tuning thresholds + final 200-image operating point star
    for key in ["haar", "hog", "cnn"]:
        pts = sorted(pr_curves[key], key=lambda p: p["recall"])
        recalls = [p["recall"] for p in pts]
        precs = [p["precision"] for p in pts]
        ax_pr.plot(
            recalls,
            precs,
            marker="o",
            ms=4,
            lw=2.0,
            color=PALETTE[key],
            label=f"{labels[key]} (t*={wider_200[key]['optimal_threshold']})",
        )
        op = wider_200[key]
        ax_pr.scatter(
            [op["recall"]],
            [op["precision"]],
            s=110,
            marker="*",
            color=PALETTE[key],
            edgecolors="#111827",
            linewidths=0.9,
            zorder=5,
        )

    ax_pr.set_title("WIDER FACE Precision–Recall (IoU >= 0.50)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax_pr.text(
        0.97,
        0.73,
        "★ = Final 200-image operating point",
        ha="right",
        va="top",
        fontsize=8,
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F9FAFB", ec="#E5E7EB", lw=0.6),
    )

    # Right: Grouped bars of Precision, Recall, F1 and Speed annotation
    keys = ["haar", "hog", "cnn"]
    x = np.arange(len(keys))
    width = 0.25
    p_vals = [wider_200[k]["precision"] for k in keys]
    r_vals = [wider_200[k]["recall"] for k in keys]
    f_vals = [wider_200[k]["f1"] for k in keys]

    b1 = ax_spd.bar(x - width, p_vals, width, label="Precision", color="#3B82F6")
    b2 = ax_spd.bar(x, r_vals, width, label="Recall", color="#EF4444")
    b3 = ax_spd.bar(x + width, f_vals, width, label="F1-Score", color="#10B981")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax_spd.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    xlabels = [
        f"{labels[k]}\n({wider_200[k]['mean_ms']:.1f} ms | {wider_200[k]['fps']:.1f} FPS)"
        for k in keys
    ]
    ax_spd.set_xticks(x)
    ax_spd.set_xticklabels(xlabels, fontsize=8.5)
    ax_spd.set_ylim(0.0, 1.12)
    ax_spd.set_ylabel("Score (200 WIDER Images)")
    ax_spd.set_title("WIDER IoU@0.5 Performance & Inference Speed")
    ax_spd.legend(loc="upper left", ncol=3, fontsize=8, frameon=True)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig2_wider_pr_and_speed.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_classroom_counts_and_error(summary: Dict[str, Any]) -> Path:
    """Plot per-photo predicted vs true counts and aggregate classroom MAE/RMSE/Speed."""
    _configure_matplotlib()
    per_img = summary["classroom_per_image"]
    cls_sum = {r["detector_key"]: r for r in summary["classroom_summary"]}

    fig, (ax_cnt, ax_err) = plt.subplots(
        1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # Left: Per-photo counts
    n = len(per_img)
    x = np.arange(n)
    w = 0.2
    short_names = [f"P{i+1}" for i in range(n)]

    t_vals = [r["true_count"] for r in per_img]
    h_vals = [r["haar_count"] for r in per_img]
    g_vals = [r["hog_count"] for r in per_img]
    c_vals = [r["cnn_count"] for r in per_img]

    ax_cnt.bar(x - 1.5 * w, t_vals, w, label="True Count", color=PALETTE["gt"])
    ax_cnt.bar(x - 0.5 * w, h_vals, w, label="Haar", color=PALETTE["haar"])
    ax_cnt.bar(x + 0.5 * w, g_vals, w, label="dlib HOG", color=PALETTE["hog"])
    ax_cnt.bar(x + 1.5 * w, c_vals, w, label="CNN (SSD)", color=PALETTE["cnn"])

    ax_cnt.set_xticks(x)
    ax_cnt.set_xticklabels(short_names, fontsize=8.5)
    ax_cnt.set_ylabel("Detected Faces")
    ax_cnt.set_xlabel("Classroom Photo ID (P1–P10)")
    ax_cnt.set_title("Classroom Face Counts: Ground Truth vs. Detectors")
    ax_cnt.legend(loc="upper left", ncol=2, fontsize=8, frameon=True)

    # Right: MAE & RMSE comparison + latency labels
    keys = ["haar", "hog", "cnn"]
    labels = ["Haar", "dlib HOG", "CNN (SSD)"]
    xk = np.arange(len(keys))
    bw = 0.32
    maes = [cls_sum[k]["mae"] for k in keys]
    rmses = [cls_sum[k]["rmse"] for k in keys]

    b_mae = ax_err.bar(xk - bw / 2, maes, bw, label="MAE (faces)", color="#6366F1")
    b_rmse = ax_err.bar(xk + bw / 2, rmses, bw, label="RMSE (faces)", color="#F43F5E")
    for bars in (b_mae, b_rmse):
        for bar in bars:
            val = bar.get_height()
            ax_err.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.15,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax_err.set_xticks(xk)
    ax_err.set_xticklabels(
        [
            f"{lbl}\n({cls_sum[k]['mean_ms']:.0f} ms)"
            for lbl, k in zip(labels, keys)
        ],
        fontsize=8.5,
    )
    ax_err.set_ylabel("Counting Error (Faces / Photo)")
    ax_err.set_ylim(0.0, max(rmses) * 1.25 + 0.5)
    ax_err.set_title("Classroom Counting Error & Speed")
    ax_err.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig3_classroom_counts_and_error.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def _draw_panel(
    bgr: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    color: Tuple[int, int, int],
    header_text: str,
    gt_boxes: List[Tuple[int, int, int, int]] | None = None,
    target_width: int = 560,
) -> np.ndarray:
    """Render one detector panel with bounding boxes and a clean status banner."""
    canvas = bgr.copy()
    if gt_boxes:
        for (gx1, gy1, gx2, gy2) in gt_boxes:
            cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (220, 220, 220), 1)

    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    h, w = canvas.shape[:2]
    scale = target_width / float(w)
    resized = cv2.resize(canvas, (target_width, int(round(h * scale))))

    banner_h = 34
    banner = np.full((banner_h, target_width, 3), (24, 34, 48), dtype=np.uint8)
    cv2.putText(
        banner,
        header_text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([banner, resized])


def generate_annotated_comparisons(summary: Dict[str, Any]) -> List[Path]:
    """Generate side-by-side Haar / HOG / CNN visual comparisons for WIDER and classroom."""
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    opt_t = summary["optimal_thresholds"]

    haar = HaarFaceDetector()
    hog = DlibHOGFaceDetector()
    cnn = OpenCVDNNFaceDetector()

    saved: List[Path] = []

    # Pick 3 representative WIDER held-out images (small, medium, dense)
    manifest = json.loads(WIDER_MANIFEST_FILE.read_text(encoding="utf-8"))
    heldout = manifest["heldout_test_images"]
    gt_map = manifest["boxes_by_image"]
    sorted_heldout = sorted(heldout, key=lambda k: len(gt_map[k]))
    wider_picks = [
        sorted_heldout[len(sorted_heldout) // 6],
        sorted_heldout[len(sorted_heldout) // 2],
        sorted_heldout[(len(sorted_heldout) * 5) // 6],
    ]

    for idx, img_id in enumerate(wider_picks, start=1):
        img = cv2.imread(str(WIDER_IMAGES_DIR / img_id))
        gt = [tuple(b) for b in gt_map[img_id]]
        panels = []
        for key, det, label in [
            ("haar", haar, "Haar"),
            ("hog", hog, "dlib HOG"),
            ("cnn", cnn, "CNN SSD"),
        ]:
            res = det.detect(img, threshold=opt_t[key])
            panels.append(
                _draw_panel(
                    img,
                    res.boxes,
                    BGR_COLORS[key],
                    f"{label} (t*={opt_t[key]}): {len(res.boxes)} / GT {len(gt)} ({res.elapsed_ms:.0f}ms)",
                    gt_boxes=gt,
                )
            )
        montage = np.hstack(panels)
        out_path = ANNOTATED_DIR / f"wider_sample_{idx}_comparison.jpg"
        cv2.imwrite(str(out_path), montage, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved.append(out_path)

    # Pick up to 4 diverse classroom photos (sorted by true_count)
    cls_rows = sorted(summary["classroom_per_image"], key=lambda r: r["true_count"])
    if len(cls_rows) >= 4:
        indices = [0, len(cls_rows) // 3, (2 * len(cls_rows)) // 3, len(cls_rows) - 1]
    else:
        indices = list(range(len(cls_rows)))

    for idx, row_idx in enumerate(indices, start=1):
        row = cls_rows[row_idx]
        fname = row["filename"]
        true_cnt = row["true_count"]
        img = cv2.imread(str(CLASSROOM_PHOTOS_DIR / fname))
        panels = []
        for key, det, label in [
            ("haar", haar, "Haar"),
            ("hog", hog, "dlib HOG"),
            ("cnn", cnn, "CNN SSD"),
        ]:
            res = det.detect(img, threshold=opt_t[key])
            panels.append(
                _draw_panel(
                    img,
                    res.boxes,
                    BGR_COLORS[key],
                    f"{label}: {len(res.boxes)} / True {true_cnt} ({res.elapsed_ms:.0f}ms)",
                )
            )
        montage = np.hstack(panels)
        out_path = ANNOTATED_DIR / f"classroom_sample_{idx}_comparison.jpg"
        cv2.imwrite(str(out_path), montage, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved.append(out_path)

    return saved


def generate_all_visualizations(summary: Dict[str, Any]) -> Dict[str, List[Path]]:
    """Generate all summary plots and side-by-side annotated image montages."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    figs = [
        plot_threshold_tuning(summary),
        plot_wider_pr_and_speed(summary),
        plot_classroom_counts_and_error(summary),
    ]
    overlays = generate_annotated_comparisons(summary)
    return {"figures": figs, "annotated_images": overlays}
