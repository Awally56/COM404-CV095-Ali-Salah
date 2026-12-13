"""End-to-end pipeline runner for COM404 CV-095: Face Detection and Counting."""

from __future__ import annotations

import argparse
import json

from src.config import FIGURES_DIR
from src.download_assets import ensure_assets
from src.evaluate import run_all_evaluations
from src.generate_report import build_pdf_report
from src.label_classroom import verify_dataset
from src.visualize import generate_all_visualizations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="COM404 CV-095: Run WIDER FACE + Classroom face detection benchmark."
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Reuse existing results/figures/summary_metrics.json and regenerate plots + PDF.",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Skip compiling the 2-page PDF report.",
    )
    args = parser.parse_args()

    print("=== [1/5] Checking models and WIDER FACE 200-image subset ===")
    ensure_assets()

    print("=== [2/5] Verifying classroom dataset labels ===")
    if not verify_dataset():
        raise SystemExit("Classroom dataset verification failed. Check data/classroom/labels.csv.")

    summary_path = FIGURES_DIR / "summary_metrics.json"
    if args.skip_eval and summary_path.exists():
        print("=== [3/5] Loading cached evaluation metrics ===")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        print("=== [3/5] Running threshold tuning, WIDER evaluation, and classroom counting ===")
        summary = run_all_evaluations()

    print("=== [4/5] Generating figures and annotated visual comparisons ===")
    vis_outputs = generate_all_visualizations(summary)
    print(
        f"Generated {len(vis_outputs['figures'])} figures and "
        f"{len(vis_outputs['annotated_images'])} visual comparison montages."
    )

    if not args.no_pdf:
        print("=== [5/5] Building strictly 2-page PDF report ===")
        pdf_path, pages = build_pdf_report(summary)
        print(f"Report built: {pdf_path} ({pages} pages)")
        if pages != 2:
            raise RuntimeError(f"Expected strictly 2 pages in PDF report, got {pages}!")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
