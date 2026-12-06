"""Configuration constants, weights, thresholds, and paths for the Campus ID Screener."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TEMPLATE_PATH = DATA_DIR / "template.json"
TEMPLATE_REF_PATH = DATA_DIR / "template_ref.png"
REGISTRY_PATH = DATA_DIR / "registry.csv"
TEST_CARDS_DIR = DATA_DIR / "test_cards"

# Standard CR80 ID card dimensions: 85.60 mm x 54.00 mm
CR80_WIDTH_MM = 85.6
CR80_HEIGHT_MM = 54.0
CR80_WIDTH_IN = CR80_WIDTH_MM / 25.4  # ~3.370 inches
CR80_HEIGHT_IN = CR80_HEIGHT_MM / 25.4  # ~2.126 inches
CR80_ASPECT_RATIO = CR80_WIDTH_MM / CR80_HEIGHT_MM  # ~1.5852

# Canonical warped size for normalized comparison (exact CR80 ratio)
WARPED_WIDTH = 1000
WARPED_HEIGHT = 631

# Scoring weights (must sum to 100)
SCORE_WEIGHTS = {
    "template": 20,
    "tamper": 25,
    "qr_ocr": 25,
    "print_quality": 15,
    "geometry": 10,
    "hologram": 5,
}

# Verdict score thresholds
VERDICT_THRESHOLDS = {
    "genuine": 80.0,
    "suspicious": 50.0,
}

# Geometry thresholds
MAX_ASPECT_RATIO_ERR_PASS = 0.06
MAX_ASPECT_RATIO_ERR_WARN = 0.14

# Print quality thresholds
MIN_LAPLACIAN_VAR_PASS = 90.0
MIN_LAPLACIAN_VAR_WARN = 40.0
MIN_DPI_PASS = 150.0
MIN_DPI_WARN = 95.0
MOIRE_PEAK_RATIO_WARN = 4.2
MOIRE_PEAK_RATIO_FAIL = 6.0

# Photocopy / screen capture thresholds
SATURATION_RATIO_WARN = 0.55
SATURATION_RATIO_FAIL = 0.30
BW_MEAN_SATURATION_MAX = 18.0

# Forensics thresholds
ELA_JPEG_QUALITY = 90
ELA_REGION_ANOMALY_WARN = 1.65
ELA_REGION_ANOMALY_FAIL = 2.10
NOISE_ANOMALY_WARN = 1.75
NOISE_ANOMALY_FAIL = 2.60
PHOTO_EDGE_STEP_WARN = 10.0
PHOTO_EDGE_STEP_FAIL = 18.0
COPY_MOVE_MIN_MATCHES_WARN = 6
COPY_MOVE_MIN_MATCHES_FAIL = 12

# Default ID number regex
DEFAULT_ID_REGEX = r"^[A-Z]{2,4}\d{6,8}$"

# Disclaimer text
DISCLAIMER_TEXT = (
    "Screening aid only. Escalate SUSPICIOUS or FAKE cards to a human officer. "
    "No uploaded card images or personal data are stored beyond this session."
)
