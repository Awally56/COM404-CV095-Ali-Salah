"""Central configuration for CV-095 face detection and counting benchmark."""

from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Core directories
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
WIDER_DIR = DATA_DIR / "wider_face"
WIDER_IMAGES_DIR = WIDER_DIR / "images"
WIDER_ANNOTATIONS_FILE = WIDER_DIR / "wider_face_val_bbx_gt.txt"
WIDER_MANIFEST_FILE = WIDER_DIR / "selected_200.json"

CLASSROOM_DIR = DATA_DIR / "classroom"
CLASSROOM_PHOTOS_DIR = CLASSROOM_DIR / "photos"
CLASSROOM_LABELS_FILE = CLASSROOM_DIR / "labels.csv"

RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
ANNOTATED_DIR = RESULTS_DIR / "annotated_images"

REPORT_DIR = ROOT_DIR / "report"
REPORT_HTML_FILE = REPORT_DIR / "report_source.html"
REPORT_PDF_FILE = REPORT_DIR / "CV095_Report.pdf"

# Model files (OpenCV DNN ResNet-10 SSD)
SSD_PROTOTXT_PATH = MODELS_DIR / "deploy.prototxt"
SSD_CAFFEMODEL_PATH = MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

# Official upstream URLs (cited in README and report)
WIDER_HOMEPAGE_URL = "http://shuoyang1213.me/WIDERFACE/"
WIDER_VAL_ZIP_URL = (
    "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip"
)
WIDER_SPLIT_ZIP_URL = (
    "http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip"
)
WIDER_SPLIT_ZIP_FALLBACK_URL = (
    "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip"
)
SSD_PROTOTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
)
SSD_CAFFEMODEL_URL = (
    "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
)

# Dataset & evaluation settings
RANDOM_SEED = 40495
WIDER_SAMPLE_SIZE = 200
WIDER_TUNING_SPLIT_SIZE = 50  # 50 images for threshold tuning, 150 held-out for unbiased testing
IOU_THRESHOLD = 0.50

# Threshold sweep grids per detector
# - Haar Cascade: minNeighbors discrete filtering threshold
# - dlib HOG: decision margin score threshold from detector.run(..., adjust_threshold)
# - OpenCV DNN SSD: softmax confidence threshold in [0, 1]
HAAR_MIN_NEIGHBORS_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12]
HOG_SCORE_GRID = [-0.6, -0.4, -0.2, 0.0, 0.1, 0.2, 0.4, 0.6, 0.8]
CNN_CONF_GRID = [0.12, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

# Fixed structural parameters for fair comparison
HAAR_SCALE_FACTOR = 1.1
HAAR_MIN_SIZE = (20, 20)
HOG_UPSAMPLE_TIMES = 1  # upsample=1 enables detecting smaller classroom/WIDER faces

# Student & course metadata
PROJECT_META = {
    "code": "CV-095",
    "course": "COM404",
    "assignment": "From Theory to Practice",
    "title": "Face detection and counting in classroom photos",
    "lectures": "Lectures L3 · L10 · L14",
    "student_ar": "علي صلاح علي اكبر شاه محمد",
    "student_en": "Ali Salah Ali Akbar Shah Mohammed",
    "study_ar": "الدراسة الصباحية",
    "study_en": "Morning Study",
    "repo_name": "COM404-CV095-Ali-Salah",
}
