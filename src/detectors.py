"""Face detector wrappers for Haar Cascade, dlib HOG, and OpenCV DNN ResNet-10 SSD."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import dlib
import numpy as np

from src.config import (
    HAAR_MIN_SIZE,
    HAAR_SCALE_FACTOR,
    HOG_UPSAMPLE_TIMES,
    SSD_CAFFEMODEL_PATH,
    SSD_PROTOTXT_PATH,
)

Box = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class DetectionResult:
    """Output of a single forward pass on one image."""

    boxes: List[Box]
    scores: List[float]
    elapsed_ms: float


def _clip_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> Box | None:
    """Clip coordinates to image boundaries and reject empty boxes."""
    cx1 = max(0, min(width - 1, int(round(x1))))
    cy1 = max(0, min(height - 1, int(round(y1))))
    cx2 = max(0, min(width, int(round(x2))))
    cy2 = max(0, min(height, int(round(y2))))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return (cx1, cy1, cx2, cy2)


class HaarFaceDetector:
    """Viola-Jones Haar feature cascade frontal face detector (OpenCV)."""

    name = "Haar Cascade"

    def __init__(
        self,
        scale_factor: float = HAAR_SCALE_FACTOR,
        min_size: Tuple[int, int] = HAAR_MIN_SIZE,
    ) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.classifier = cv2.CascadeClassifier(cascade_path)
        if self.classifier.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
        self.scale_factor = scale_factor
        self.min_size = min_size

    def detect(self, bgr_image: np.ndarray, threshold: int = 5) -> DetectionResult:
        """Detect faces using `threshold` as `minNeighbors`."""
        min_neighbors = int(threshold)
        h, w = bgr_image.shape[:2]
        t0 = time.perf_counter()
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        rects = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=min_neighbors,
            minSize=self.min_size,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        boxes: List[Box] = []
        scores: List[float] = []
        if len(rects) > 0:
            for (x, y, bw, bh) in rects:
                clipped = _clip_box(x, y, x + bw, y + bh, w, h)
                if clipped is not None:
                    boxes.append(clipped)
                    # Haar detectMultiScale does not output continuous scores;
                    # assign uniform score 1.0 at the active minNeighbors cutoff.
                    scores.append(1.0)
        return DetectionResult(boxes=boxes, scores=scores, elapsed_ms=elapsed_ms)


class DlibHOGFaceDetector:
    """Histogram of Oriented Gradients + linear SVM frontal face detector (dlib)."""

    name = "dlib HOG"

    def __init__(self, upsample_times: int = HOG_UPSAMPLE_TIMES) -> None:
        self.detector = dlib.get_frontal_face_detector()
        self.upsample_times = upsample_times

    def detect(self, bgr_image: np.ndarray, threshold: float = 0.0) -> DetectionResult:
        """Detect faces with SVM decision score >= `threshold`."""
        h, w = bgr_image.shape[:2]
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        rects, raw_scores, _ = self.detector.run(rgb, self.upsample_times, float(threshold))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        boxes: List[Box] = []
        scores: List[float] = []
        for rect, score in zip(rects, raw_scores):
            clipped = _clip_box(rect.left(), rect.top(), rect.right(), rect.bottom(), w, h)
            if clipped is not None:
                boxes.append(clipped)
                scores.append(float(score))
        return DetectionResult(boxes=boxes, scores=scores, elapsed_ms=elapsed_ms)


class OpenCVDNNFaceDetector:
    """OpenCV DNN ResNet-10 Single-Shot MultiBox Detector (CNN)."""

    name = "CNN (ResNet-10 SSD)"

    def __init__(self) -> None:
        if not SSD_PROTOTXT_PATH.exists() or not SSD_CAFFEMODEL_PATH.exists():
            raise FileNotFoundError(
                "Missing OpenCV DNN SSD model files. Run `python -m src.download_assets` first."
            )
        self.net = cv2.dnn.readNetFromCaffe(
            str(SSD_PROTOTXT_PATH), str(SSD_CAFFEMODEL_PATH)
        )

    def detect(self, bgr_image: np.ndarray, threshold: float = 0.5) -> DetectionResult:
        """Detect faces with softmax confidence >= `threshold`."""
        h, w = bgr_image.shape[:2]
        t0 = time.perf_counter()
        blob = cv2.dnn.blobFromImage(
            bgr_image,
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=False,
            crop=False,
        )
        self.net.setInput(blob)
        detections = self.net.forward()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        boxes: List[Box] = []
        scores: List[float] = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < float(threshold):
                continue
            x1 = detections[0, 0, i, 3] * w
            y1 = detections[0, 0, i, 4] * h
            x2 = detections[0, 0, i, 5] * w
            y2 = detections[0, 0, i, 6] * h
            clipped = _clip_box(x1, y1, x2, y2, w, h)
            if clipped is not None:
                boxes.append(clipped)
                scores.append(conf)
        return DetectionResult(boxes=boxes, scores=scores, elapsed_ms=elapsed_ms)
