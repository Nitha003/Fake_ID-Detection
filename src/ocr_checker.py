"""Check 6: OCR extraction, ID regex validation, expiry check, and font/size consistency."""

from __future__ import annotations

import datetime
import os
import re
import shutil
from difflib import SequenceMatcher
from typing import Any, Optional

import cv2
import numpy as np

import config
from src.models import CardTemplate, CheckResult
from src.template_manager import crop_region

_RAPIDOCR_ENGINE = None
_EASYOCR_READER = None


def _find_tesseract_cmd() -> Optional[str]:
    """Locate tesseract binary if installed."""
    cmd = shutil.which("tesseract")
    if cmd:
        return cmd
    for candidate in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ):
        if os.path.exists(candidate):
            return candidate
    return None


def _get_rapidocr_engine():
    """Lazy-load RapidOCR engine once per process."""
    global _RAPIDOCR_ENGINE
    if _RAPIDOCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPIDOCR_ENGINE = RapidOCR()
    return _RAPIDOCR_ENGINE


def _get_easyocr_reader():
    """Lazy-load EasyOCR reader once per process."""
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr

        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASYOCR_READER


def _preprocess_for_ocr(crop_bgr: np.ndarray, scale: float = 2.5) -> np.ndarray:
    """Upscale and enhance contrast for cleaner OCR."""
    if crop_bgr.size == 0:
        return crop_bgr
    up = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _run_ocr_on_crop(crop_bgr: np.ndarray) -> tuple[list[dict[str, Any]], str]:
    """Run pytesseract (if binary present) or EasyOCR fallback on a cropped BGR image."""
    if crop_bgr.size == 0:
        return [], "none"

    proc = _preprocess_for_ocr(crop_bgr)
    tess_cmd = _find_tesseract_cmd()

    if tess_cmd:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = tess_cmd
        gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(
            gray,
            config="--psm 6",
            output_type=pytesseract.Output.DICT,
        )
        tokens: list[dict[str, Any]] = []
        for i, raw_text in enumerate(data["text"]):
            txt = raw_text.strip()
            if not txt:
                continue
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                conf = 0.0
            if conf < 0:
                continue
            tokens.append(
                {
                    "text": txt,
                    "x": int(data["left"][i]),
                    "y": int(data["top"][i]),
                    "w": int(data["width"][i]),
                    "h": int(data["height"][i]),
                    "conf": conf / 100.0,
                }
            )
        return tokens, "pytesseract"

    # Try RapidOCR (lightweight ONNX runtime) before EasyOCR
    try:
        engine = _get_rapidocr_engine()
        res, _ = engine(proc)
        tokens = []
        if res:
            for bbox, txt, conf in res:
                txt = str(txt).strip()
                if not txt:
                    continue
                xs = [p[0] for p in bbox]
                ys = [p[1] for p in bbox]
                x1, x2 = int(min(xs)), int(max(xs))
                y1, y2 = int(min(ys)), int(max(ys))
                tokens.append(
                    {
                        "text": txt,
                        "x": x1,
                        "y": y1,
                        "w": max(1, x2 - x1),
                        "h": max(1, y2 - y1),
                        "conf": float(conf),
                    }
                )
        return tokens, "rapidocr"
    except ImportError:
        pass

    # Fallback to EasyOCR
    reader = _get_easyocr_reader()
    results = reader.readtext(proc, detail=1, paragraph=False)
    tokens = []
    for bbox, txt, conf in results:
        txt = txt.strip()
        if not txt:
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, x2 = int(min(xs)), int(max(xs))
        y1, y2 = int(min(ys)), int(max(ys))
        tokens.append(
            {
                "text": txt,
                "x": x1,
                "y": y1,
                "w": max(1, x2 - x1),
                "h": max(1, y2 - y1),
                "conf": float(conf),
            }
        )
    return tokens, "easyocr"


def _measure_glyph_consistency(crop_bgr: np.ndarray) -> dict[str, Any]:
    """Analyze connected-component character heights and vertical alignment inside a text crop."""
    if crop_bgr.size == 0:
        return {"glyph_count": 0, "height_cv": 0.0, "baseline_jitter": 0.0, "suspicious": False}

    up = cv2.resize(crop_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    # Handle dark text on light background
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # If foreground covers > 50%, polarity was inverted
    if np.mean(binary > 0) > 0.50:
        binary = cv2.bitwise_not(binary)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    ch, cw = binary.shape[:2]

    heights = []
    cy_list = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        # Filter noise and borders
        if h < max(10, int(0.18 * ch)) or h > int(0.88 * ch):
            continue
        if w < 3 or w > int(0.40 * cw) or area < 20:
            continue
        heights.append(float(h))
        cy_list.append(float(centroids[i][1]))

    if len(heights) < 4:
        return {"glyph_count": len(heights), "height_cv": 0.0, "baseline_jitter": 0.0, "suspicious": False}

    h_arr = np.array(heights)
    med_h = float(np.median(h_arr))
    # Ignore small punctuation like '-' or ':' relative to median character height
    main_mask = h_arr >= 0.55 * med_h
    if np.sum(main_mask) < 4:
        return {"glyph_count": len(heights), "height_cv": 0.0, "baseline_jitter": 0.0, "suspicious": False}

    main_h = h_arr[main_mask]
    main_cy = np.array(cy_list)[main_mask]

    height_cv = float(np.std(main_h) / max(np.mean(main_h), 1.0))
    baseline_jitter = float(np.std(main_cy) / max(np.mean(main_h), 1.0))
    # Also check outlier ratio (e.g., 1-3 pasted digits that are noticeably taller/shorter)
    max_rel_dev = float(np.max(np.abs(main_h - np.median(main_h)) / max(np.median(main_h), 1.0)))
    suspicious = height_cv > 0.14 or baseline_jitter > 0.13 or max_rel_dev > 0.24

    return {
        "glyph_count": int(len(main_h)),
        "height_cv": round(height_cv, 3),
        "baseline_jitter": round(baseline_jitter, 3),
        "max_rel_height_dev": round(max_rel_dev, 3),
        "suspicious": suspicious,
    }


def _clean_name_text(raw: str) -> str:
    cleaned = re.sub(r"(?i)\b(student\s*name|full\s*name|name|holder)\b\s*[:\-]?", " ", raw)
    cleaned = re.sub(r"[^A-Za-z\s.\-']", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_id_candidate(raw: str, id_regex: str) -> str:
    """Extract ID number matching regex, or clean the primary alphanumeric token."""
    cleaned = re.sub(r"(?i)\b(student\s*id|id\s*no|id\s*number|card\s*id|id)\b\s*[:\-]?", " ", raw)
    tokens = re.findall(r"[A-Za-z0-9\-]{5,18}", cleaned.upper())
    for tok in tokens:
        norm = tok.replace("-", "")
        if re.match(id_regex, norm):
            return norm
    # Fallback: join adjacent alphanumeric parts if OCR inserted a space (e.g. "CS 2021045")
    joined = re.sub(r"[^A-Z0-9]", "", cleaned.upper())
    m = re.search(r"[A-Z]{2,4}\d{5,9}", joined)
    if m:
        return m.group(0)
    return tokens[0].replace("-", "") if tokens else joined


def _parse_dates(raw: str) -> tuple[Optional[datetime.date], Optional[str], str]:
    """Parse expiry date from OCR text. Returns (expiry_date, expiry_str, issue_str)."""
    # Look for explicit EXP / VALID label first
    date_patterns = [
        (r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", "YMD"),
        (r"(\d{1,2})[-/](\d{1,2})[-/](\d{4})", "DMY"),
        (r"(\d{1,2})[-/](\d{4})", "MY"),
    ]

    found_dates: list[tuple[int, datetime.date, str]] = []
    for pat, fmt in date_patterns:
        for m in re.finditer(pat, raw):
            try:
                if fmt == "YMD":
                    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                elif fmt == "DMY":
                    a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    if a > 12:
                        d, mo = a, b
                    elif b > 12:
                        mo, d = a, b
                    else:
                        d, mo = a, b
                else:
                    mo, y = int(m.group(1)), int(m.group(2))
                    d = 28
                dt = datetime.date(y, mo, d)
                found_dates.append((m.start(), dt, m.group(0)))
            except ValueError:
                continue

    if not found_dates:
        return None, None, ""

    # If EXP keyword exists, pick the nearest date after EXP
    exp_match = re.search(r"(?i)(exp|expiry|valid\s*thru|valid\s*until|expires)", raw)
    if exp_match:
        after_exp = [item for item in found_dates if item[0] >= exp_match.start()]
        if after_exp:
            _, exp_dt, exp_str = after_exp[0]
            iss_str = found_dates[0][2] if len(found_dates) > 1 and found_dates[0][0] < exp_match.start() else ""
            return exp_dt, exp_str, iss_str

    # Otherwise latest date is typically expiry
    found_dates.sort(key=lambda x: x[1])
    _, exp_dt, exp_str = found_dates[-1]
    iss_str = found_dates[0][2] if len(found_dates) > 1 else ""
    return exp_dt, exp_str, iss_str


def run_ocr_check(warped_bgr: np.ndarray, template: CardTemplate) -> tuple[dict[str, Any], CheckResult]:
    """Run Check 6: Extract name, ID, dates; validate regex, expiry, and font consistency."""
    regions = template.regions

    name_crop = crop_region(warped_bgr, regions["name"], pad_px=4) if "name" in regions else np.array([])
    id_crop = crop_region(warped_bgr, regions["id_number"], pad_px=4) if "id_number" in regions else np.array([])
    dates_crop = crop_region(warped_bgr, regions["dates"], pad_px=4) if "dates" in regions else np.array([])

    name_tokens, engine = _run_ocr_on_crop(name_crop)
    id_tokens, _ = _run_ocr_on_crop(id_crop)
    date_tokens, _ = _run_ocr_on_crop(dates_crop)

    raw_name = " ".join(t["text"] for t in name_tokens)
    raw_id = " ".join(t["text"] for t in id_tokens)
    raw_dates = " ".join(t["text"] for t in date_tokens)

    name_val = _clean_name_text(raw_name)
    id_val = _extract_id_candidate(raw_id, template.id_regex)
    exp_date, exp_str, iss_str = _parse_dates(raw_dates)

    # Validate ID regex
    id_regex_ok = bool(id_val and re.match(template.id_regex, id_val))

    # Validate expiry date
    today = datetime.date.today()
    expiry_valid = exp_date is not None
    is_expired = bool(exp_date is not None and exp_date < today)

    # Font / glyph consistency on ID and Name fields
    id_glyph_stats = _measure_glyph_consistency(id_crop)
    name_glyph_stats = _measure_glyph_consistency(name_crop)

    # Cross-field font size consistency (token heights in name vs id_number)
    name_heights = [t["h"] for t in name_tokens if len(t["text"]) >= 2]
    id_heights = [t["h"] for t in id_tokens if len(t["text"]) >= 2]
    cross_field_ratio = 1.0
    if name_heights and id_heights:
        cross_field_ratio = float(np.mean(id_heights) / max(np.mean(name_heights), 1.0))

    # Compute OCR check score and reasons
    score = 100.0
    issues: list[str] = []

    if not name_val:
        score -= 22.0
        issues.append("Could not read cardholder name from the name region")
    if not id_val:
        score -= 35.0
        issues.append("Could not extract ID number from the ID region")
    elif not id_regex_ok:
        score -= 35.0
        issues.append(f"Extracted ID '{id_val}' does not match expected pattern ({template.id_regex})")

    if not expiry_valid:
        score -= 18.0
        issues.append("Expiry date could not be parsed from the dates region")
    elif is_expired:
        score -= 35.0
        issues.append(f"Card expiry date ({exp_str}) is in the past")

    font_suspicious = id_glyph_stats["suspicious"] or name_glyph_stats["suspicious"]
    if id_glyph_stats["suspicious"]:
        score -= 25.0
        issues.append(
            f"Inconsistent character size/baseline alignment detected in ID number field "
            f"(height CV={id_glyph_stats['height_cv']:.2f}, max dev={id_glyph_stats.get('max_rel_height_dev', 0):.2f})"
        )
    if name_glyph_stats["suspicious"]:
        score -= 15.0
        issues.append(
            f"Inconsistent character size/baseline alignment detected in name field "
            f"(height CV={name_glyph_stats['height_cv']:.2f})"
        )
    if cross_field_ratio < 0.50 or cross_field_ratio > 1.85:
        score -= 12.0
        issues.append(f"Unusual font scale ratio ({cross_field_ratio:.2f}x) between ID and name fields")

    score = max(0.0, min(100.0, score))

    if score >= 80.0 and id_regex_ok and not is_expired and not font_suspicious:
        status = "PASS"
        reason = (
            f"OCR extracted Name='{name_val}', ID='{id_val}' (matches pattern), "
            f"Expiry='{exp_str}' (valid), with consistent typography ({engine})."
        )
    elif score >= 50.0:
        status = "WARN"
        reason = "; ".join(issues) + "."
    else:
        status = "FAIL"
        reason = "; ".join(issues) + "."

    ocr_data = {
        "engine": engine,
        "name": name_val,
        "id_number": id_val,
        "expiry_date": exp_date.isoformat() if exp_date else "",
        "expiry_raw": exp_str or "",
        "issue_raw": iss_str,
        "raw_text": {"name": raw_name, "id_number": raw_id, "dates": raw_dates},
        "id_regex_valid": id_regex_ok,
        "is_expired": is_expired,
        "id_glyph_stats": id_glyph_stats,
        "name_glyph_stats": name_glyph_stats,
    }

    result = CheckResult(
        name="OCR Consistency & Typography",
        key="ocr",
        score=score,
        status=status,
        reason=reason,
        details=ocr_data,
    )
    return ocr_data, result


def string_similarity(a: str, b: str) -> float:
    """Normalized case-insensitive similarity ratio in [0, 1]."""
    a_clean = re.sub(r"\s+", " ", a.strip().upper())
    b_clean = re.sub(r"\s+", " ", b.strip().upper())
    if not a_clean or not b_clean:
        return 0.0
    return SequenceMatcher(None, a_clean, b_clean).ratio()
