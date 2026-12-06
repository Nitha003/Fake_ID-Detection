"""Check 1: Card contour detection, perspective correction, and CR80 geometry check."""

from typing import Optional

import cv2
import numpy as np

import config
from src.models import CheckResult


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _quad_from_contour(contour: np.ndarray, img_area: float) -> Optional[tuple[np.ndarray, float]]:
    """Extract a 4-point quad from a contour, handling rounded CR80 corners via minAreaRect."""
    area = cv2.contourArea(contour)
    if area < 0.10 * img_area or area > 0.98 * img_area:
        return None

    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        quad = approx.reshape(4, 2).astype("float32")
        solidity = area / max(cv2.contourArea(cv2.convexHull(contour)), 1.0)
        if solidity > 0.85:
            return quad, area

    # Rounded corners often yield 6-10 vertices in approxPolyDP; check rectangularity
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype("float32")
    box_area = rect[1][0] * rect[1][1]
    if box_area > 0 and (area / box_area) > 0.82:
        w, h = rect[1]
        if w > 0 and h > 0:
            ar = max(w, h) / min(w, h)
            if 1.15 <= ar <= 2.35:
                return box, area
    return None


def _find_card_quad(image_bgr: np.ndarray) -> tuple[Optional[np.ndarray], str]:
    """Locate the card boundary using multi-cue contour detection."""
    h, w = image_bgr.shape[:2]
    max_dim = 1000.0
    scale = min(1.0, max_dim / max(h, w))
    small = cv2.resize(image_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else image_bgr.copy()
    sh, sw = small.shape[:2]
    img_area = float(sh * sw)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    candidates: list[tuple[np.ndarray, float, str]] = []

    # Cue 1: Canny edges + morphological close
    v = np.median(blurred)
    lower = int(max(15, 0.55 * v))
    upper = int(min(250, 1.45 * v))
    edged = cv2.Canny(blurred, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        res = _quad_from_contour(c, img_area)
        if res is not None:
            candidates.append((res[0], res[1], "edge_contour"))
            break

    # Cue 2: Otsu threshold (both polarities for dark-on-light or light-on-dark)
    for thresh_flag in (cv2.THRESH_BINARY + cv2.THRESH_OTSU, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU):
        _, mask = cv2.threshold(blurred, 0, 255, thresh_flag)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            res = _quad_from_contour(c, img_area)
            if res is not None:
                # Reject masks touching all 4 edges (background inversion)
                x, y, cw, ch = cv2.boundingRect(c)
                if cw < sw * 0.98 or ch < sh * 0.98:
                    candidates.append((res[0], res[1], "otsu_contour"))
                    break

    if not candidates:
        return None, "full_frame_fallback"

    # Prefer candidates whose aspect ratio is closest to CR80 and sufficiently large
    best_quad = None
    best_score = -1.0
    best_method = "edge_contour"
    for quad, area, method in candidates:
        ordered = _order_points(quad)
        w1 = np.linalg.norm(ordered[1] - ordered[0])
        w2 = np.linalg.norm(ordered[2] - ordered[3])
        h1 = np.linalg.norm(ordered[3] - ordered[0])
        h2 = np.linalg.norm(ordered[2] - ordered[1])
        avg_w = 0.5 * (w1 + w2)
        avg_h = 0.5 * (h1 + h2)
        if min(avg_w, avg_h) < 40:
            continue
        ar = max(avg_w, avg_h) / min(avg_w, avg_h)
        ar_penalty = abs(ar - config.CR80_ASPECT_RATIO)
        area_frac = area / img_area
        score = area_frac - 0.8 * ar_penalty
        if score > best_score:
            best_score = score
            best_quad = ordered / scale
            best_method = method

    return best_quad, best_method


def detect_and_warp_card(
    image_bgr: np.ndarray,
    expected_ratio: float = config.CR80_ASPECT_RATIO,
) -> tuple[np.ndarray, CheckResult, dict]:
    """Detect ID card contour, warp perspective to canonical CR80 size, and score geometry."""
    h, w = image_bgr.shape[:2]
    quad, method = _find_card_quad(image_bgr)

    if quad is None:
        # Full-frame fallback (e.g., tightly cropped scan)
        quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
        method = "full_frame_fallback"

    ordered = _order_points(quad)
    top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
    bot_w = float(np.linalg.norm(ordered[2] - ordered[3]))
    left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
    right_h = float(np.linalg.norm(ordered[2] - ordered[1]))

    src_w = max(top_w, bot_w)
    src_h = max(left_h, right_h)

    # Ensure landscape orientation for CR80 card comparison
    rotated = False
    if src_h > src_w * 1.1:
        # Card is upright portrait; rotate source quad order to map to landscape
        ordered = np.array([ordered[3], ordered[0], ordered[1], ordered[2]], dtype="float32")
        src_w, src_h = src_h, src_w
        rotated = True

    detected_ratio = src_w / max(src_h, 1.0)
    ratio_err = abs(detected_ratio - expected_ratio) / expected_ratio

    # Measure perspective skew (difference between opposite edge lengths)
    skew_w = abs(top_w - bot_w) / max(src_w, 1.0)
    skew_h = abs(left_h - right_h) / max(src_h, 1.0)
    max_skew = max(skew_w, skew_h)

    dst = np.array(
        [
            [0, 0],
            [config.WARPED_WIDTH - 1, 0],
            [config.WARPED_WIDTH - 1, config.WARPED_HEIGHT - 1],
            [0, config.WARPED_HEIGHT - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(
        image_bgr,
        matrix,
        (config.WARPED_WIDTH, config.WARPED_HEIGHT),
        flags=cv2.INTER_CUBIC,
    )

    # Score geometry
    score = 100.0
    if method == "full_frame_fallback":
        score -= 10.0
    score -= min(65.0, ratio_err * 320.0)
    score -= min(20.0, max_skew * 60.0)
    score = max(0.0, min(100.0, score))

    if ratio_err <= config.MAX_ASPECT_RATIO_ERR_PASS:
        status = "PASS"
        if method == "full_frame_fallback":
            reason = (
                f"Card assumed full-frame scan; aspect ratio {detected_ratio:.2f} "
                f"matches CR80 standard ({expected_ratio:.2f})."
            )
        else:
            reason = (
                f"Card boundary detected and perspective-corrected; aspect ratio "
                f"{detected_ratio:.2f} matches CR80 ({expected_ratio:.2f})."
            )
    elif ratio_err <= config.MAX_ASPECT_RATIO_ERR_WARN:
        status = "WARN"
        reason = (
            f"Detected card aspect ratio ({detected_ratio:.2f}) deviates slightly from "
            f"CR80 standard ({expected_ratio:.2f}, {ratio_err * 100:.1f}% difference)."
        )
    else:
        status = "FAIL"
        reason = (
            f"Card aspect ratio ({detected_ratio:.2f}) does not match CR80 template "
            f"({expected_ratio:.2f}, {ratio_err * 100:.1f}% off); card may be cropped, stretched, or misdetected."
        )

    result = CheckResult(
        name="Card Detection & Geometry",
        key="geometry",
        score=score,
        status=status,
        reason=reason,
        details={
            "method": method,
            "detected_ratio": round(detected_ratio, 3),
            "expected_ratio": round(expected_ratio, 3),
            "ratio_error_pct": round(ratio_err * 100.0, 2),
            "source_width_px": round(src_w, 1),
            "source_height_px": round(src_h, 1),
            "perspective_skew": round(max_skew, 3),
            "rotated_90": rotated,
        },
    )

    meta = {
        "quad": ordered.tolist(),
        "method": method,
        "source_width_px": src_w,
        "source_height_px": src_h,
    }
    return warped, result, meta
