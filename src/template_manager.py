"""Template loading, saving, region cropping, and overlay visualization."""

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from src.models import CardTemplate, RegionBox

REGION_COLORS = {
    "logo": (235, 130, 35),       # Blue-ish in BGR
    "photo": (35, 190, 35),       # Green
    "name": (220, 180, 30),       # Cyan
    "id_number": (40, 80, 240),   # Red-orange
    "dates": (200, 70, 210),      # Purple
    "qr_barcode": (20, 210, 230), # Yellow
    "hologram": (180, 100, 255),  # Pink
}


def default_regions() -> dict[str, RegionBox]:
    """Default normalized region layout for the bundled campus ID card."""
    return {
        "logo": RegionBox(x=0.04, y=0.04, w=0.14, h=0.20),
        "photo": RegionBox(x=0.05, y=0.28, w=0.25, h=0.56),
        "name": RegionBox(x=0.33, y=0.28, w=0.40, h=0.12),
        "id_number": RegionBox(x=0.33, y=0.43, w=0.38, h=0.11),
        "dates": RegionBox(x=0.33, y=0.57, w=0.38, h=0.20),
        "qr_barcode": RegionBox(x=0.75, y=0.34, w=0.20, h=0.34),
        "hologram": RegionBox(x=0.77, y=0.72, w=0.17, h=0.20),
    }


def load_template(template_path: Path = config.TEMPLATE_PATH) -> Optional[CardTemplate]:
    """Load CardTemplate from JSON file if it exists."""
    if not template_path.exists():
        return None
    with open(template_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return CardTemplate.from_dict(data)


def load_template_reference(template: CardTemplate) -> Optional[np.ndarray]:
    """Load the template reference BGR image."""
    ref_path = Path(template.reference_image_path)
    if not ref_path.is_absolute():
        ref_path = config.BASE_DIR / ref_path
    if not ref_path.exists():
        return None
    img = cv2.imread(str(ref_path))
    if img is None:
        return None
    if img.shape[1] != config.WARPED_WIDTH or img.shape[0] != config.WARPED_HEIGHT:
        img = cv2.resize(img, (config.WARPED_WIDTH, config.WARPED_HEIGHT), interpolation=cv2.INTER_AREA)
    return img


def save_template(
    template: CardTemplate,
    warped_ref_bgr: np.ndarray,
    template_path: Path = config.TEMPLATE_PATH,
    ref_image_path: Path = config.TEMPLATE_REF_PATH,
) -> None:
    """Persist template.json and its canonical reference image."""
    template_path.parent.mkdir(parents=True, exist_ok=True)
    ref_image_path.parent.mkdir(parents=True, exist_ok=True)

    # Measure baseline saturation from the known-genuine reference card
    hsv = cv2.cvtColor(warped_ref_bgr, cv2.COLOR_BGR2HSV)
    template.baseline_saturation = float(np.mean(hsv[:, :, 1]))

    try:
        rel_ref = ref_image_path.relative_to(config.BASE_DIR).as_posix()
    except ValueError:
        rel_ref = str(ref_image_path)
    template.reference_image_path = rel_ref

    cv2.imwrite(str(ref_image_path), warped_ref_bgr)
    with open(template_path, "w", encoding="utf-8") as f:
        json.dump(template.to_dict(), f, indent=2)


def crop_region(image_bgr: np.ndarray, box: RegionBox, pad_px: int = 0) -> np.ndarray:
    """Safely crop a RegionBox from a warped card image."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box.to_pixels(w, h)
    x1 = max(0, x1 - pad_px)
    y1 = max(0, y1 - pad_px)
    x2 = min(w, x2 + pad_px)
    y2 = min(h, y2 + pad_px)
    return image_bgr[y1:y2, x1:x2].copy()


def draw_regions_overlay(
    image_bgr: np.ndarray,
    regions: dict[str, RegionBox],
    flagged_regions: Optional[set[str]] = None,
) -> np.ndarray:
    """Draw labeled region boxes on a copy of the warped card."""
    annotated = image_bgr.copy()
    h, w = annotated.shape[:2]
    flagged = flagged_regions or set()

    for name, box in regions.items():
        x1, y1, x2, y2 = box.to_pixels(w, h)
        is_flagged = name in flagged
        color = (0, 0, 255) if is_flagged else REGION_COLORS.get(name, (200, 200, 200))
        thickness = 3 if is_flagged else 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = f"{name.upper()} (!)" if is_flagged else name
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(th + 6, y1)
        cv2.rectangle(annotated, (x1, label_y - th - 6), (x1 + tw + 8, label_y), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated
