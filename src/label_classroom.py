"""Helper utility to inspect, add, or validate classroom photo labels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import cv2

from src.config import CLASSROOM_LABELS_FILE, CLASSROOM_PHOTOS_DIR

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_existing_rows(csv_path: Path) -> Dict[str, Dict[str, str]]:
    rows: Dict[str, Dict[str, str]] = {}
    if not csv_path.exists():
        return rows
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fname = row["filename"].strip()
            if fname:
                rows[fname] = row
    return rows


def save_rows(csv_path: Path, rows: List[Dict[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "true_count", "source", "consent_status", "notes"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def verify_dataset() -> bool:
    """Verify every photo listed in labels.csv exists and is readable."""
    if not CLASSROOM_LABELS_FILE.exists():
        print(f"Missing {CLASSROOM_LABELS_FILE}")
        return False
    rows = load_existing_rows(CLASSROOM_LABELS_FILE)
    ok = True
    for fname, row in rows.items():
        path = CLASSROOM_PHOTOS_DIR / fname
        if not path.exists():
            print(f"[ERROR] Missing image file: {path}")
            ok = False
            continue
        img = cv2.imread(str(path))
        if img is None:
            print(f"[ERROR] Unreadable image file: {path}")
            ok = False
            continue
        try:
            cnt = int(row["true_count"])
            if cnt < 0:
                raise ValueError
        except ValueError:
            print(f"[ERROR] Invalid true_count for {fname}: {row.get('true_count')}")
            ok = False
    disk_images = {
        p.name
        for p in CLASSROOM_PHOTOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    unlabeled = sorted(disk_images - set(rows.keys()))
    if unlabeled:
        print(f"[WARN] {len(unlabeled)} image(s) in photos/ are not listed in labels.csv: {unlabeled}")
    if ok:
        print(f"[OK] Verified {len(rows)} labeled classroom photo(s) in {CLASSROOM_LABELS_FILE}.")
    return ok


def interactive_label(relabel_all: bool = False) -> None:
    """Interactively preview and label classroom photos in data/classroom/photos/."""
    CLASSROOM_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    existing = load_existing_rows(CLASSROOM_LABELS_FILE)
    images = sorted(
        p
        for p in CLASSROOM_PHOTOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        print(f"No images found in {CLASSROOM_PHOTOS_DIR}. Add .jpg/.png files first.")
        return

    updated: Dict[str, Dict[str, str]] = dict(existing)
    for img_path in images:
        if img_path.name in existing and not relabel_all:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Skipping unreadable file: {img_path.name}")
            continue

        # Show resized preview window so full classroom fits on screen
        h, w = img.shape[:2]
        scale = min(1.0, 1100.0 / max(w, h))
        preview = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.imshow(f"Label Faces - {img_path.name} (press any key)", preview)
        cv2.waitKey(1)

        while True:
            raw = input(f"Enter visible face count for '{img_path.name}' (or 's' to skip): ").strip()
            if raw.lower() == "s":
                break
            if raw.isdigit():
                src = input("Source [self-collected]: ").strip() or "self-collected"
                consent = input("Consent status [consented]: ").strip() or "consented"
                notes = input("Notes (optional): ").strip()
                updated[img_path.name] = {
                    "filename": img_path.name,
                    "true_count": raw,
                    "source": src,
                    "consent_status": consent,
                    "notes": notes,
                }
                break
            print("Please enter a non-negative integer or 's'.")
        cv2.destroyAllWindows()

    ordered_rows = [updated[k] for k in sorted(updated.keys())]
    save_rows(CLASSROOM_LABELS_FILE, ordered_rows)
    print(f"Saved {len(ordered_rows)} labels to {CLASSROOM_LABELS_FILE}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage classroom face-count labels.")
    parser.add_argument("--verify", action="store_true", help="Verify labels.csv integrity.")
    parser.add_argument("--relabel-all", action="store_true", help="Re-prompt for already labeled photos.")
    args = parser.parse_args()

    if args.verify:
        raise SystemExit(0 if verify_dataset() else 1)
    interactive_label(relabel_all=args.relabel_all)


if __name__ == "__main__":
    main()
