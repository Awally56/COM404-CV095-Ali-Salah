# COM404 · CV-095: Face Detection and Counting in Classroom Photos

**Course:** COM404 — Computer Vision (`From Theory to Practice`)  
**Topic:** Detection (`Lectures L3 · L10 · L14`)  
**Student:** Ali Salah Ali Akbar Shah Mohammed (`علي صلاح علي اكبر شاه محمد · الدراسة الصباحية`)  
**Suggested Public GitHub Repository Name:** `COM404-CV095-Ali-Salah`

---

## 1. Problem Description

Automated attendance tracking in university and school classrooms saves lecture time and supports aggregate attendance analytics without manual roll calls. This project addresses **privacy-preserving student counting** in classroom photographs:

- **Detection & counting only:** Faces are detected to count how many students are visible per photograph (`count = len(boxes)`).
- **No identification:** No facial recognition, identity embeddings, or student identity databases are used.
- **Benchmarking:** Compare three classical and deep-learning face detectors—**Haar Cascade** (OpenCV), **HOG + Linear SVM** (`dlib`), and **CNN** (OpenCV DNN ResNet-10 SSD)—tune their detection thresholds, and evaluate both bounding-box quality on WIDER FACE and face-counting error + runtime speed on classroom scenes.

---

## 2. Data & Sources

| Dataset | Scope | Source & Link | Notes |
|---|---|---|---|
| **WIDER FACE (Validation Subset)** | **200 images** (`1,314` valid ground-truth faces) | [http://shuoyang1213.me/WIDERFACE/](http://shuoyang1213.me/WIDERFACE/) ([HF validation archive](https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip)) | Event-stratified deterministic sample (`1 <= valid_faces <= 40`, seed `40495`), split into **50 tuning** and **150 held-out test** images (`data/wider_face/selected_200.json`). |
| **Classroom Photos** | **10 images** (`102` manually verified faces) | Wikimedia Commons open-license classroom photos (see [`data/classroom/SOURCES.md`](data/classroom/SOURCES.md)) | Reproducible interim sample set spanning 4–22 faces/photo. Drop-in support for replacing with your own consented classroom photos (instructions below). |

### Pre-trained Model Sources
- **Haar Cascade:** `haarcascade_frontalface_default.xml` bundled with `opencv-python` (`4.14.0`, Viola & Jones frontal face cascade).
- **dlib HOG:** `dlib.get_frontal_face_detector()` (`dlib-bin 20.0.1`, Dalal-Triggs HOG + linear SVM).
- **CNN (OpenCV DNN ResNet-10 SSD):** [`deploy.prototxt`](https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt) and [`res10_300x300_ssd_iter_140000.caffemodel`](https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel) from the official OpenCV repository.

---

## 3. Repository Structure

```text
├── main.py                      # One-command pipeline runner (assets -> eval -> plots -> 2-page PDF)
├── requirements.txt             # Pinned Python dependencies
├── CODE_WALKTHROUGH.md          # Line-by-line / module guide for the 5-minute live demo
├── models/                      # OpenCV ResNet-10 SSD prototxt & caffemodel
├── data/
│   ├── wider_face/              # 200 WIDER validation images, annotations, and selected_200.json
│   └── classroom/               # Classroom photos/, labels.csv, and SOURCES.md
├── src/
│   ├── config.py                # Paths, threshold grids, and experiment configuration
│   ├── download_assets.py       # HTTP Range downloader for WIDER 200 subset + SSD weights
│   ├── detectors.py             # Unified Haar, dlib HOG, and CNN SSD detector wrappers
│   ├── metrics.py               # IoU >= 0.50 matching, P/R/F1, and MAE/RMSE/MBE metrics
│   ├── evaluate.py              # 50-image threshold tuning, 200/150 WIDER eval, classroom eval
│   ├── visualize.py             # High-DPI plots & side-by-side detection comparison montages
│   ├── generate_report.py       # Strictly 2-page PDF report generator via headless Chrome
│   └── label_classroom.py       # CLI helper to verify or label your own consented classroom photos
├── results/
│   ├── tables/                  # CSV tables (tuning, WIDER summaries, classroom per-image/summary)
│   ├── figures/                 # High-DPI figures + summary_metrics.json
│   └── annotated_images/        # Side-by-side Haar / HOG / CNN visual comparison images
└── report/
    ├── report_source.html       # Generated HTML source for the report
    └── CV095_Report.pdf         # Strictly 2-page PDF report
```

---

## 4. How to Run

### Install Dependencies
> Tested on Windows 11 (Python 3.14.7, 12 logical CPU cores) with Google Chrome installed for PDF compilation.

```bash
pip install -r requirements.txt
```

### Run the Full Pipeline (for Live Demo & Reproducibility)
```bash
python main.py
```
This automatically verifies model weights and the 200 WIDER images, validates `data/classroom/labels.csv`, tunes thresholds on the 50 WIDER tuning images, evaluates all 3 detectors on WIDER (200 and 150 held-out) and the classroom photos, regenerates all CSV tables, figures, and side-by-side comparison images in `results/`, and rebuilds the 2-page report at `report/CV095_Report.pdf`.

To regenerate plots and the 2-page PDF quickly from cached metrics (`results/figures/summary_metrics.json`):
```bash
python main.py --skip-eval
```

### Adding Your Own Consented Classroom Photos
1. Replace the sample `.jpg` files in `data/classroom/photos/` with your own consented classroom photographs.
2. Update `data/classroom/labels.csv` manually or interactively with:
   ```bash
   python -m src.label_classroom --relabel-all
   ```
3. Run `python main.py` to refresh all tables, figures, and `report/CV095_Report.pdf`.

---

## 5. Results

All experiments below were run on CPU (Python `3.14.7`, OpenCV `4.14.0`, `dlib 20.0.1`, `12` logical cores).

### A. Threshold Tuning (50 WIDER Tuning Images, IoU >= 0.50)
- **Haar Cascade (`minNeighbors` ∈ {1, 2, 3, 4, 5, 6, 8, 10, 12}):** Optimal `t* = 6` (`F1 = 0.3811`, `Precision = 0.7185`, `Recall = 0.2594`).
- **dlib HOG (`SVM score` ∈ [-0.6, 0.8], `upsample=1`):** Optimal `t* = -0.4` (`F1 = 0.4658`, `Precision = 0.8686`, `Recall = 0.3182`).
- **CNN ResNet-10 SSD (`confidence` ∈ [0.12, 0.80]):** Optimal `t* = 0.15` (`F1 = 0.3265`, `Precision = 0.6897`, `Recall = 0.2139`).

![Threshold Tuning](results/figures/fig1_threshold_tuning.png)

### B. WIDER FACE Benchmark (IoU >= 0.50) & Inference Speed

| Detector | Tuned `t*` | Precision (200 / Held-out 150) | Recall (200 / Held-out 150) | F1 (200 / Held-out 150) | Mean Latency | Speed (FPS) |
|---|---:|---:|---:|---:|---:|---:|
| **Haar Cascade** | `6` | 0.7048 / 0.6991 | 0.2435 / 0.2372 | 0.3620 / 0.3542 | 58.97 ms | 16.96 FPS |
| **dlib HOG** | `-0.4` | **0.8366 / 0.8230** | **0.2922 / 0.2819** | **0.4332 / 0.4200** | 336.13 ms | 2.98 FPS |
| **CNN (ResNet-10 SSD)** | `0.15` | 0.7380 / 0.7554 | 0.2466 / 0.2596 | 0.3697 / 0.3864 | **17.72 ms** | **56.44 FPS** |

![WIDER PR and Speed](results/figures/fig2_wider_pr_and_speed.png)

### C. Classroom Face Counting Error & Speed (10 Photos, 102 Total Faces)

| Detector | Tuned `t*` | Pred / True Faces | MAE (faces) | RMSE (faces) | Mean Bias (MBE) | Within-1 Acc. | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Haar Cascade** | `6` | 49 / 102 | 6.30 | 8.46 | -5.30 | 20% | 77.82 ms (12.85 FPS) |
| **dlib HOG** | `-0.4` | **57 / 102** | **4.90** | **7.74** | **-4.50** | **30%** | 449.81 ms (2.22 FPS) |
| **CNN (ResNet-10 SSD)** | `0.15` | 46 / 102 | 5.60 | 8.32 | -5.60 | 20% | **20.82 ms (48.02 FPS)** |

![Classroom Counts and Error](results/figures/fig3_classroom_counts_and_error.png)

### D. Visual Detection Comparison
Sample side-by-side comparison (`Haar Cascade | dlib HOG | CNN ResNet-10 SSD`) on a multi-row classroom scene (`results/annotated_images/classroom_sample_3_comparison.jpg`):

![Classroom Visual Comparison](results/annotated_images/classroom_sample_3_comparison.jpg)

See [`report/CV095_Report.pdf`](report/CV095_Report.pdf) for the concise 2-page academic report covering Problem, Data & Sources, Method, Numerical Results, Brief Analysis, Limitations, and AI/Source Disclosures.

---

## 6. Sources & AI Tool Disclosure

- **WIDER FACE Benchmark:** Shuo Yang, Ping Luo, Chen Change Loy, and Xiaoou Tang, *"WIDER FACE: A Face Detection Benchmark"*, CVPR 2016 ([http://shuoyang1213.me/WIDERFACE/](http://shuoyang1213.me/WIDERFACE/)).
- **Classroom Sample Images:** Open-license photos from Wikimedia Commons (full titles, licenses, and URLs in [`data/classroom/SOURCES.md`](data/classroom/SOURCES.md)).
- **Detectors & Libraries:** OpenCV (`opencv-python`), `dlib-bin`, and OpenCV DNN ResNet-10 SSD pre-trained weights.
- **AI Assistance Disclosure:** AI coding assistance was used to structure the evaluation pipeline, visualization scripts, and report formatting; all code, measurements, figures, and outputs were executed and verified locally.
