# Code Walkthrough & 5-Minute Presentation Guide (COM404 · CV-095)

This guide summarizes what each Python module and key function does so you can confidently explain every line during the 5-minute demonstration.

---

## 1. Execution Flow (`main.py`)

When you run `python main.py`:
1. `ensure_assets()` (`src/download_assets.py`) checks/downloads the pre-trained ResNet-10 SSD weights, the WIDER FACE validation ground truth (`wider_face_val_bbx_gt.txt`), and the deterministic 200 WIDER validation images (`selected_200.json`).
2. `verify_dataset()` (`src/label_classroom.py`) checks that every filename in `data/classroom/labels.csv` exists in `data/classroom/photos/` and has a valid integer face count.
3. `run_all_evaluations()` (`src/evaluate.py`) tunes thresholds on the 50-image WIDER tuning split, freezes the optimal threshold `t*` for each detector, evaluates on all 200 WIDER images (and the 150 held-out test images), and evaluates counting errors on all classroom photos.
4. `generate_all_visualizations()` (`src/visualize.py`) saves the 3 matplotlib figures (`results/figures/`) and side-by-side detection comparison images (`results/annotated_images/`).
5. `build_pdf_report()` (`src/generate_report.py`) populates the HTML template with the exact computed numbers and figures and compiles `report/CV095_Report.pdf` using headless Chrome, verifying that the PDF is strictly 2 pages.

---

## 2. Module-by-Module Explanation

### `src/config.py`
- Stores all folder paths (`ROOT_DIR`, `DATA_DIR`, `RESULTS_DIR`, `REPORT_DIR`) using `pathlib.Path` so paths work identically across machines.
- Defines the threshold sweep grids:
  - `HAAR_MIN_NEIGHBORS_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12]`
  - `HOG_SCORE_GRID = [-0.6, -0.4, -0.2, 0.0, 0.1, 0.2, 0.4, 0.6, 0.8]`
  - `CNN_CONF_GRID = [0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]`
- Sets `IOU_THRESHOLD = 0.50`, `RANDOM_SEED = 40495`, and `WIDER_TUNING_SPLIT_SIZE = 50`.

### `src/download_assets.py`
- **`HTTPRangeFile`**: Wraps a remote `.zip` URL with HTTP `Range` requests so `zipfile.ZipFile` can read the central directory and extract only the 200 selected WIDER validation images (~20–30 MB) instead of downloading the full 362 MB `WIDER_val.zip`.
- **`parse_wider_annotations()`**: Reads `wider_face_val_bbx_gt.txt`. For each image, parses `x, y, w, h` and skips faces marked `invalid == 1` or with zero area. Converts `(x, y, w, h)` to `(x1, y1, x2, y2)`.
- **`select_200_wider_images()`**: Filters images with `1 <= valid_faces <= 40` and picks 200 images using an event-stratified round-robin across all WIDER validation categories, splitting them 50/150 into tuning and held-out sets.

### `src/detectors.py`
All three detectors expose the same `.detect(bgr_image, threshold)` interface returning `DetectionResult(boxes, scores, elapsed_ms)`.
- **`HaarFaceDetector`**:
  - Converts BGR to grayscale (`cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)`).
  - Runs `CascadeClassifier.detectMultiScale(..., scaleFactor=1.1, minNeighbors=threshold, minSize=(20, 20))`.
  - Higher `minNeighbors` requires more overlapping candidate rectangles before accepting a face, reducing false positives at the cost of lower recall.
- **`DlibHOGFaceDetector`**:
  - Converts BGR to RGB (`cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)`).
  - Calls `detector.run(rgb, upsample_times=1, adjust_threshold=threshold)`.
  - `upsample_times=1` doubles image dimensions in the pyramid so smaller faces match the 80×80 HOG template; `adjust_threshold` sets the linear SVM margin cutoff.
- **`OpenCVDNNFaceDetector`**:
  - Loads the Caffe ResNet-10 SSD network (`deploy.prototxt` + `.caffemodel`).
  - Builds a 300×300 normalized blob (`cv2.dnn.blobFromImage` with BGR mean `(104.0, 177.0, 123.0)`).
  - Filters detections where softmax face probability `conf >= threshold` and rescales normalized `[0, 1]` coordinates back to pixel `(x1, y1, x2, y2)`.
- **`_clip_box()`**: Ensures all predicted bounding boxes stay inside `[0, width] x [0, height]` and discards degenerate boxes.

### `src/metrics.py`
- **`compute_iou(box_a, box_b)`**: Computes `intersection_area / union_area` between two `(x1, y1, x2, y2)` rectangles.
- **`match_detections()`**: Sorts predicted boxes by descending confidence score, then greedily matches each prediction to its highest-IoU unmatched ground-truth box (accepting a True Positive when `IoU >= 0.50`). Unmatched predictions are False Positives; unmatched ground-truth boxes are False Negatives.
- **`compute_detection_metrics()`**: Aggregates `TP`, `FP`, `FN` across all images in a split to compute micro-averaged **Precision**, **Recall**, and **F1-score**, plus **Count MAE**.
- **`compute_counting_metrics()`**: For classroom photos (where labels are face counts), computes:
  - **MAE** (`mean(|pred - true|)`)
  - **RMSE** (`sqrt(mean((pred - true)^2))`)
  - **MBE** (`mean(pred - true)` — negative indicates under-counting)
  - **Within-1 Accuracy** (`fraction where |pred - true| <= 1`).

### `src/evaluate.py`
- Sweeps thresholds on the 50-image WIDER tuning split to pick the F1-maximizing `t*` without peeking at the 150 held-out WIDER images or the classroom photos.
- Times each detector in a single clean pass at its frozen `t*` to measure authentic latency (`ms/image`) and throughput (`FPS`).
- Exports CSV tables to `results/tables/` and JSON summary to `results/figures/summary_metrics.json`.

---

## 3. Common Viva Questions & Quick Answers

- **Why tune thresholds on 50 WIDER images instead of all 200?**
  To prevent hyperparameter overfitting (data leakage); the remaining 150 images act as an unbiased held-out test set, and we report both the 200-image and 150-image metrics transparently.
- **Why does the system do detection only, not recognition?**
  Per privacy and attendance-statistics requirements, counting faces requires bounding boxes (`N = len(boxes)`), never identity embeddings or databases.
- **Why did CNN ResNet-10 SSD run faster than Haar Cascade and dlib HOG?**
  ResNet-10 SSD resizes every input once to a fixed `300×300` tensor, giving near-constant inference time (~20 ms) regardless of camera resolution, whereas Haar and dlib HOG (`upsample=1`) scan dense sliding-window pyramids across full-resolution pixels.
- **Why do all detectors tend to under-count (`MBE < 0`) in dense classrooms?**
  Students sitting in back rows occupy few pixels (especially after CNN resizing to 300×300), and students looking down at desks or partially occluded by peers violate frontal facial geometry assumptions.
