"""Download model weights and a deterministic 200-image WIDER FACE validation subset."""

from __future__ import annotations

import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from tqdm import tqdm

from src.config import (
    MODELS_DIR,
    RANDOM_SEED,
    SSD_CAFFEMODEL_PATH,
    SSD_CAFFEMODEL_URL,
    SSD_PROTOTXT_PATH,
    SSD_PROTOTXT_URL,
    WIDER_ANNOTATIONS_FILE,
    WIDER_DIR,
    WIDER_IMAGES_DIR,
    WIDER_MANIFEST_FILE,
    WIDER_SAMPLE_SIZE,
    WIDER_SPLIT_ZIP_FALLBACK_URL,
    WIDER_SPLIT_ZIP_URL,
    WIDER_TUNING_SPLIT_SIZE,
    WIDER_VAL_ZIP_URL,
)


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like wrapper over HTTP Range requests.

    Caches the trailing 1.5 MB of the archive so zipfile can read the
    End-of-Central-Directory and Central Directory in a single request.
    """

    def __init__(self, url: str, tail_cache_bytes: int = 1_500_000) -> None:
        self.url = url
        self.session = requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=30)
        head.raise_for_status()
        self.url = head.url  # follow redirects once (e.g., HuggingFace LFS CDN)
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.tail_start = max(0, self.size - tail_cache_bytes)
        self._tail_cache: bytes | None = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        headers = {"Range": f"bytes={start}-{end_inclusive}"}
        resp = self.session.get(self.url, headers=headers, timeout=60)
        resp.raise_for_status()
        return resp.content

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            if size == 0:
                return b""
            end = min(self.size - 1, self.pos + size - 1)

        if self.pos >= self.tail_start:
            if self._tail_cache is None:
                self._tail_cache = self._fetch_range(self.tail_start, self.size - 1)
            rel_start = self.pos - self.tail_start
            rel_end = end - self.tail_start + 1
            data = self._tail_cache[rel_start:rel_end]
        else:
            data = self._fetch_range(self.pos, end)

        self.pos += len(data)
        return data


def download_file(url: str, dest: Path, desc: str = "") -> None:
    """Download a file to `dest` if it does not already exist."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        with open(dest, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=desc or dest.name
        ) as bar:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)
                    bar.update(len(chunk))


def download_cnn_model() -> None:
    """Download OpenCV ResNet-10 SSD prototxt and Caffe model weights."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    download_file(SSD_PROTOTXT_URL, SSD_PROTOTXT_PATH, "deploy.prototxt")
    download_file(SSD_CAFFEMODEL_URL, SSD_CAFFEMODEL_PATH, "res10_300x300_ssd.caffemodel")


def download_wider_annotations() -> Path:
    """Download and extract wider_face_val_bbx_gt.txt from official split zip."""
    WIDER_DIR.mkdir(parents=True, exist_ok=True)
    if WIDER_ANNOTATIONS_FILE.exists() and WIDER_ANNOTATIONS_FILE.stat().st_size > 0:
        return WIDER_ANNOTATIONS_FILE

    split_zip_path = WIDER_DIR / "wider_face_split.zip"
    try:
        download_file(WIDER_SPLIT_ZIP_URL, split_zip_path, "wider_face_split.zip")
    except Exception:
        download_file(WIDER_SPLIT_ZIP_FALLBACK_URL, split_zip_path, "wider_face_split.zip")

    with zipfile.ZipFile(split_zip_path, "r") as zf:
        target_member = next(
            m for m in zf.namelist() if m.endswith("wider_face_val_bbx_gt.txt")
        )
        WIDER_ANNOTATIONS_FILE.write_bytes(zf.read(target_member))

    split_zip_path.unlink(missing_ok=True)
    return WIDER_ANNOTATIONS_FILE


def parse_wider_annotations(gt_path: Path) -> Dict[str, List[Tuple[int, int, int, int]]]:
    """Parse WIDER FACE ground-truth file into valid (x1, y1, x2, y2) boxes per image.

    Follows WIDER FACE format:
      <rel_path>
      <num_boxes>
      <x> <y> <w> <h> <blur> <expr> <illum> <invalid> <occl> <pose>  (x max(1, num_boxes))
    Boxes marked invalid==1 or with non-positive dimensions are filtered out.
    """
    lines = [line.strip() for line in gt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    annotations: Dict[str, List[Tuple[int, int, int, int]]] = {}
    idx = 0
    while idx < len(lines):
        rel_path = lines[idx]
        num_boxes = int(lines[idx + 1])
        idx += 2
        # WIDER FACE writes one dummy zero-row when num_boxes == 0
        row_count = max(1, num_boxes)
        boxes: List[Tuple[int, int, int, int]] = []
        for j in range(row_count):
            parts = [int(v) for v in lines[idx + j].split()]
            if num_boxes == 0:
                continue
            x, y, w, h = parts[0], parts[1], parts[2], parts[3]
            invalid = parts[7]
            if invalid == 0 and w > 0 and h > 0:
                boxes.append((x, y, x + w, y + h))
        annotations[rel_path] = boxes
        idx += row_count
    return annotations


def select_200_wider_images(
    annotations: Dict[str, List[Tuple[int, int, int, int]]],
    sample_size: int = WIDER_SAMPLE_SIZE,
    tuning_size: int = WIDER_TUNING_SPLIT_SIZE,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """Select a deterministic, event-stratified subset of 200 WIDER validation images.

    Filters for images that contain between 1 and 40 valid faces so every image
    has positive ground truth and remains representative of realistic group/classroom
    counts (excluding extreme 500-face stadium panoramas where tiny 3px faces
    cannot be resolved by classical detectors).
    """
    if WIDER_MANIFEST_FILE.exists():
        return json.loads(WIDER_MANIFEST_FILE.read_text(encoding="utf-8"))

    by_event: Dict[str, List[str]] = defaultdict(list)
    for rel_path, boxes in sorted(annotations.items()):
        if 1 <= len(boxes) <= 40:
            event = rel_path.split("/")[0]
            by_event[event].append(rel_path)

    rng = random.Random(seed)
    events = sorted(by_event.keys())
    for ev in events:
        rng.shuffle(by_event[ev])

    # Round-robin across all WIDER event categories for broad visual diversity
    selected: List[str] = []
    pos = 0
    while len(selected) < sample_size:
        added_this_round = False
        for ev in events:
            if pos < len(by_event[ev]):
                selected.append(by_event[ev][pos])
                added_this_round = True
                if len(selected) == sample_size:
                    break
        if not added_this_round:
            break
        pos += 1

    # Shuffle deterministically before splitting into tuning (50) and held-out test (150)
    rng.shuffle(selected)
    tuning_paths = sorted(selected[:tuning_size])
    test_paths = sorted(selected[tuning_size:])

    manifest = {
        "seed": seed,
        "total_images": len(selected),
        "tuning_size": len(tuning_paths),
        "heldout_test_size": len(test_paths),
        "filter_rule": "1 <= valid_faces <= 40, event-stratified round-robin across WIDER val",
        "tuning_images": tuning_paths,
        "heldout_test_images": test_paths,
        "all_images": sorted(selected),
        "boxes_by_image": {p: annotations[p] for p in sorted(selected)},
    }
    WIDER_MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def download_selected_wider_images(selected_paths: List[str]) -> None:
    """Download only the 200 selected validation images from WIDER_val.zip via HTTP Range."""
    WIDER_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    missing = [p for p in selected_paths if not (WIDER_IMAGES_DIR / p).exists()]
    if not missing:
        return

    print(f"Fetching {len(missing)} WIDER FACE validation images via HTTP Range...")
    range_file = HTTPRangeFile(WIDER_VAL_ZIP_URL)
    with zipfile.ZipFile(range_file, "r") as zf:
        for rel_path in tqdm(missing, desc="WIDER_val images"):
            member_name = f"WIDER_val/images/{rel_path}"
            out_path = WIDER_IMAGES_DIR / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(zf.read(member_name))


def ensure_assets() -> Dict[str, object]:
    """Ensure CNN weights, WIDER annotations, and 200 WIDER images are ready locally."""
    download_cnn_model()
    gt_path = download_wider_annotations()
    annotations = parse_wider_annotations(gt_path)
    manifest = select_200_wider_images(annotations)
    download_selected_wider_images(manifest["all_images"])
    return manifest


if __name__ == "__main__":
    manifest = ensure_assets()
    total_faces = sum(len(v) for v in manifest["boxes_by_image"].values())
    print(
        f"Ready: {manifest['total_images']} WIDER images "
        f"({manifest['tuning_size']} tuning / {manifest['heldout_test_size']} held-out), "
        f"{total_faces} valid ground-truth faces."
    )
