"""Checks 2, 3, 4, 5, and 8: Template match, print quality, photocopy/screen, tampering forensics, and hologram."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

import cv2
import numpy as np

import config
from src.models import CardTemplate, CheckResult
from src.template_manager import crop_region


def _compute_ssim(img1_gray: np.ndarray, img2_gray: np.ndarray) -> float:
    """Compute mean Structural Similarity Index (SSIM) between two equal-sized grayscale images."""
    if img1_gray.shape != img2_gray.shape or img1_gray.size == 0:
        return 0.0
    a = img1_gray.astype(np.float64)
    b = img2_gray.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-8)
    return float(np.clip(np.mean(ssim_map), 0.0, 1.0))


def check_template_match(
    warped_bgr: np.ndarray,
    ref_bgr: Optional[np.ndarray],
    template: CardTemplate,
) -> CheckResult:
    """Check 2: ORB feature matching, SSIM against reference, and expected box presence."""
    h, w = warped_bgr.shape[:2]

    # Verify content presence in photo, logo, and text boxes
    photo_crop = crop_region(warped_bgr, template.regions["photo"]) if "photo" in template.regions else np.array([])
    logo_crop = crop_region(warped_bgr, template.regions["logo"]) if "logo" in template.regions else np.array([])
    name_crop = crop_region(warped_bgr, template.regions["name"]) if "name" in template.regions else np.array([])
    id_crop = crop_region(warped_bgr, template.regions["id_number"]) if "id_number" in template.regions else np.array([])

    photo_std = float(np.std(cv2.cvtColor(photo_crop, cv2.COLOR_BGR2GRAY))) if photo_crop.size else 0.0
    name_edges = float(np.mean(cv2.Canny(cv2.cvtColor(name_crop, cv2.COLOR_BGR2GRAY), 50, 150) > 0)) if name_crop.size else 0.0
    id_edges = float(np.mean(cv2.Canny(cv2.cvtColor(id_crop, cv2.COLOR_BGR2GRAY), 50, 150) > 0)) if id_crop.size else 0.0

    if ref_bgr is None:
        return CheckResult(
            name="Template & Layout Match",
            key="template",
            score=60.0,
            status="WARN",
            reason="No reference template image found; checked region occupancy only.",
            details={"photo_std": round(photo_std, 1), "name_edge_density": round(name_edges, 3)},
        )

    # Build static layout mask (exclude variable photo, text fields, and QR)
    mask = np.full((h, w), 255, dtype=np.uint8)
    for var_key in ("photo", "name", "id_number", "dates", "qr_barcode"):
        if var_key in template.regions:
            x1, y1, x2, y2 = template.regions[var_key].to_pixels(w, h)
            mask[y1:y2, x1:x2] = 0

    gray_test = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    gray_ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Logo SSIM
    logo_ssim = 0.0
    if "logo" in template.regions:
        lx1, ly1, lx2, ly2 = template.regions["logo"].to_pixels(w, h)
        logo_ssim = _compute_ssim(gray_test[ly1:ly2, lx1:lx2], gray_ref[ly1:ly2, lx1:lx2])

    # 2. Masked background/header SSIM
    # Compute SSIM globally then average over static layout mask
    a = gray_test.astype(np.float64)
    b = gray_ref.astype(np.float64)
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / np.maximum((mu1**2 + mu2**2 + c1) * (s1 + s2 + c2), 1e-8)
    layout_ssim = float(np.clip(np.mean(ssim_map[mask > 0]), 0.0, 1.0))

    # 3. ORB feature matching on static template layout
    orb = cv2.ORB_create(nfeatures=800)
    kp1, des1 = orb.detectAndCompute(gray_ref, mask)
    kp2, des2 = orb.detectAndCompute(gray_test, mask)

    good_matches = 0
    inliers = 0
    if des1 is not None and des2 is not None and len(des1) >= 8 and len(des2) >= 8:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        pairs = bf.knnMatch(des1, des2, k=2)
        good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
        good_matches = len(good)
        if good_matches >= 8:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 6.0)
            if inlier_mask is not None:
                inliers = int(np.sum(inlier_mask))

    orb_score = min(1.0, inliers / 30.0) if good_matches >= 8 else min(0.5, good_matches / 16.0)
    region_ok = photo_std > 12.0 and name_edges > 0.01 and id_edges > 0.01

    combined = 0.45 * layout_ssim + 0.30 * logo_ssim + 0.25 * orb_score
    score = float(np.clip(combined * 105.0, 0.0, 100.0))
    if not region_ok:
        score = max(0.0, score - 25.0)

    if score >= 75.0:
        status = "PASS"
        reason = (
            f"Layout aligns with template (layout SSIM={layout_ssim:.2f}, logo SSIM={logo_ssim:.2f}, "
            f"{inliers} ORB geometric inliers); photo and text zones populated."
        )
    elif score >= 50.0:
        status = "WARN"
        reason = (
            f"Partial template match (layout SSIM={layout_ssim:.2f}, logo SSIM={logo_ssim:.2f}, "
            f"{inliers} ORB inliers); slight design shift, glare, or print wear."
        )
    else:
        status = "FAIL"
        reason = (
            f"Card layout/logo does not match registered template (layout SSIM={layout_ssim:.2f}, "
            f"logo SSIM={logo_ssim:.2f}, {inliers} ORB inliers)."
        )

    return CheckResult(
        name="Template & Layout Match",
        key="template",
        score=score,
        status=status,
        reason=reason,
        details={
            "layout_ssim": round(layout_ssim, 3),
            "logo_ssim": round(logo_ssim, 3),
            "orb_good_matches": good_matches,
            "orb_inliers": inliers,
            "photo_std": round(photo_std, 1),
        },
    )


def check_print_quality(
    warped_bgr: np.ndarray,
    source_width_px: float,
    source_height_px: float,
) -> CheckResult:
    """Check 3: Laplacian blur variance, DPI estimate, and 2D FFT moire/halftone detection."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    # Focus on interior (exclude 20px border)
    interior = gray[20:-20, 20:-20]
    lap_var = float(cv2.Laplacian(interior, cv2.CV_64F).var())

    dpi_x = source_width_px / config.CR80_WIDTH_IN
    dpi_y = source_height_px / config.CR80_HEIGHT_IN
    est_dpi = float(min(dpi_x, dpi_y))

    # 2D FFT Moire / halftone periodic peak detection on 512x512 central patch
    ch, cw = gray.shape[:2]
    n = 512
    y0 = max(0, (ch - n) // 2)
    x0 = max(0, (cw - n) // 2)
    patch = gray[y0 : y0 + n, x0 : x0 + n].astype(np.float64)
    if patch.shape != (n, n):
        patch = cv2.resize(gray, (n, n)).astype(np.float64)

    patch -= np.mean(patch)
    win = np.outer(np.hanning(n), np.hanning(n))
    fshift = np.fft.fftshift(np.fft.fft2(patch * win))
    mag = np.log1p(np.abs(fshift))

    # Build off-axis mid/high-frequency annulus mask (exclude DC and cardinal axes)
    yy, xx = np.ogrid[:n, :n]
    cy, cx = n // 2, n // 2
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    annulus = (dist >= 24) & (dist <= 220) & (np.abs(yy - cy) > 4) & (np.abs(xx - cx) > 4)

    # Smooth spectrum slightly to suppress single-bin noise, keep periodic peaks
    mag_smooth = cv2.GaussianBlur(mag, (3, 3), 0.7)
    mag_max = max(float(np.max(mag_smooth)), 1e-6)
    mag_u8 = np.clip((mag_smooth / mag_max) * 255.0, 0, 255).astype(np.uint8)
    local_bg = cv2.medianBlur(mag_u8, 21).astype(np.float64) * (mag_max / 255.0)
    excess = np.where(annulus, mag_smooth - local_bg, 0.0)
    peak_excess = float(np.max(excess))
    # Also count bins strongly above local spectral background
    strong_peaks = int(np.sum(excess > 1.85))
    # Combine into a normalized moire spike metric
    moire_score = peak_excess + 0.08 * min(strong_peaks, 40)

    # Score computation
    score = 100.0
    issues: list[str] = []

    if lap_var < config.MIN_LAPLACIAN_VAR_WARN:
        score -= 40.0
        issues.append(f"Image is blurry (Laplacian variance={lap_var:.1f}, expected >={config.MIN_LAPLACIAN_VAR_PASS:.0f})")
    elif lap_var < config.MIN_LAPLACIAN_VAR_PASS:
        score -= 18.0
        issues.append(f"Slightly soft focus/print (Laplacian variance={lap_var:.1f})")

    if est_dpi < config.MIN_DPI_WARN:
        score -= 30.0
        issues.append(f"Low effective resolution ({est_dpi:.0f} DPI, below {config.MIN_DPI_WARN:.0f} DPI minimum)")
    elif est_dpi < config.MIN_DPI_PASS:
        score -= 12.0
        issues.append(f"Moderate resolution ({est_dpi:.0f} DPI)")

    moire_detected = False
    if moire_score >= 3.3 or strong_peaks >= 12:
        moire_detected = True
        score -= 55.0 if strong_peaks >= 25 else 45.0
        issues.append(
            f"Periodic moire/halftone frequency spikes detected (spectral excess={peak_excess:.2f}, {strong_peaks} peaks) — typical of a screen photo or halftone photocopy"
        )
    elif moire_score >= 2.3 or strong_peaks >= 5:
        score -= 22.0
        issues.append(
            f"Mild periodic moire/halftone pattern detected (spectral excess={peak_excess:.2f})"
        )

    score = max(0.0, min(100.0, score))

    if score >= 80.0:
        status = "PASS"
        reason = (
            f"Sharp print quality (Laplacian var={lap_var:.1f}, ~{est_dpi:.0f} DPI) "
            f"with no moire or halftone screen artifacts."
        )
    elif score >= 50.0:
        status = "WARN"
        reason = "; ".join(issues) + "."
    else:
        status = "FAIL"
        reason = "; ".join(issues) + "."

    return CheckResult(
        name="Print Quality & Moire",
        key="print_quality",
        score=score,
        status=status,
        reason=reason,
        details={
            "laplacian_variance": round(lap_var, 1),
            "estimated_dpi": round(est_dpi, 1),
            "moire_peak_excess": round(peak_excess, 2),
            "moire_strong_peaks": strong_peaks,
            "moire_detected": moire_detected,
        },
    )


def check_photocopy_screen(
    warped_bgr: np.ndarray,
    template: CardTemplate,
    print_details: dict[str, Any],
    ref_bgr: Optional[np.ndarray] = None,
) -> CheckResult:
    """Check 4: Colour saturation vs template, B&W copy detection, and screen glare/cast."""
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    p90_sat = float(np.percentile(hsv[:, :, 1], 90))

    b, g, r = cv2.split(warped_bgr)
    chroma_diff = np.maximum(np.maximum(b, g), r).astype(np.float32) - np.minimum(np.minimum(b, g), r).astype(np.float32)
    mean_chroma = float(np.mean(chroma_diff))

    baseline_sat = max(template.baseline_saturation, 20.0)
    sat_ratio = mean_sat / baseline_sat

    # Highlight clipping relative to template (ignores normal white PVC card stock)
    clipped_highlights = float(np.mean((hsv[:, :, 2] > 248) & (hsv[:, :, 1] < 18))) * 100.0
    ref_clipped = 45.0
    if ref_bgr is not None:
        ref_hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
        ref_clipped = float(np.mean((ref_hsv[:, :, 2] > 248) & (ref_hsv[:, :, 1] < 18))) * 100.0
    glare_excess = max(0.0, clipped_highlights - ref_clipped)

    moire_detected = bool(print_details.get("moire_detected", False))
    moire_peaks = int(print_details.get("moire_strong_peaks", 0))

    is_bw = mean_sat < config.BW_MEAN_SATURATION_MAX or mean_chroma < 8.5

    score = 100.0
    issues: list[str] = []

    if is_bw:
        score -= 75.0
        issues.append(
            f"Card appears black-and-white / grayscale photocopy (mean saturation={mean_sat:.1f}, chroma={mean_chroma:.1f})"
        )
    elif sat_ratio < config.SATURATION_RATIO_FAIL:
        score -= 55.0
        issues.append(
            f"Severely washed-out colour vs template ({sat_ratio * 100:.0f}% of template saturation)"
        )
    elif sat_ratio < config.SATURATION_RATIO_WARN:
        score -= 28.0
        issues.append(
            f"Reduced colour saturation ({sat_ratio * 100:.0f}% of template baseline) — possible colour photocopy"
        )

    if moire_detected:
        score -= 55.0 if moire_peaks >= 25 else 35.0
        issues.append("Screen-replay / halftone frequency pattern reinforces screen-capture or photocopy suspicion")

    if glare_excess > 14.0:
        score -= 15.0
        issues.append(f"Excessive specular/backlight glare (+{glare_excess:.1f}% above template)")

    score = max(0.0, min(100.0, score))

    if score >= 80.0:
        status = "PASS"
        reason = (
            f"Natural colour saturation ({mean_sat:.1f}, {sat_ratio * 100:.0f}% of template baseline) "
            f"with no black-and-white photocopy or screen-capture signature."
        )
    elif score >= 50.0:
        status = "WARN"
        reason = "; ".join(issues) + "."
    else:
        status = "FAIL"
        reason = "; ".join(issues) + "."

    return CheckResult(
        name="Photocopy / Screen Capture",
        key="photocopy",
        score=score,
        status=status,
        reason=reason,
        details={
            "mean_saturation": round(mean_sat, 1),
            "p90_saturation": round(p90_sat, 1),
            "baseline_saturation": round(baseline_sat, 1),
            "saturation_ratio": round(sat_ratio, 3),
            "mean_chroma_diff": round(mean_chroma, 1),
            "is_bw_copy": is_bw,
            "clipped_highlights_pct": round(clipped_highlights, 2),
        },
    )


def _compute_ela(warped_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Error Level Analysis (ELA) scalar map and jet heatmap BGR image."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), config.ELA_JPEG_QUALITY]
    ok, buf = cv2.imencode(".jpg", warped_bgr, encode_param)
    if not ok:
        zeros = np.zeros(warped_bgr.shape[:2], dtype=np.float32)
        return zeros, warped_bgr.copy()

    recomp = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    diff = np.abs(warped_bgr.astype(np.float32) - recomp.astype(np.float32))
    ela_scalar = np.mean(diff, axis=2)

    # Amplify for heatmap visualization (clamped cleanly)
    scale = 18.0
    ela_vis = np.clip(ela_scalar * scale, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(ela_vis, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(warped_bgr, 0.45, heatmap, 0.55, 0)
    return ela_scalar, blended


def _compute_noise_map(warped_bgr: np.ndarray) -> np.ndarray:
    """Estimate local high-frequency noise residual map."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    denoised = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    residual = np.abs(gray - denoised)
    return residual


def _detect_copy_move(
    warped_bgr: np.ndarray,
    template: CardTemplate,
) -> tuple[dict[str, Any], np.ndarray]:
    """Detect non-adjacent cloned patches via SIFT self-matching + displacement clustering."""
    h, w = warped_bgr.shape[:2]
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)

    # Mask out QR region because QR modules naturally repeat identical finder/alignment patterns
    detect_mask = np.full((h, w), 255, dtype=np.uint8)
    if "qr_barcode" in template.regions:
        qx1, qy1, qx2, qy2 = template.regions["qr_barcode"].to_pixels(w, h)
        detect_mask[qy1:qy2, qx1:qx2] = 0

    sift = cv2.SIFT_create(nfeatures=2200, contrastThreshold=0.025, edgeThreshold=12)
    kps, des = sift.detectAndCompute(gray, detect_mask)

    vis = warped_bgr.copy()
    if des is None or len(kps) < 20:
        return {"cluster_matches": 0, "on_photo": False, "on_text": False}, vis

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(des, des, k=6)

    candidate_pairs: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    for matches in knn:
        if not matches:
            continue
        q_idx = matches[0].queryIdx
        kp1 = kps[q_idx]
        p1 = kp1.pt
        for m in matches:
            if m.trainIdx <= q_idx:
                continue
            kp2 = kps[m.trainIdx]
            p2 = kp2.pt
            dist = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
            if dist < 24.0:
                continue
            # Require close descriptor AND consistent keypoint scale/orientation (true translation clone)
            ang_diff = abs((kp1.angle - kp2.angle + 180.0) % 360.0 - 180.0)
            size_diff = abs(kp1.size - kp2.size) / max(kp1.size, kp2.size, 1e-4)
            if m.distance <= 55.0 and ang_diff <= 12.0 and size_diff <= 0.25:
                dx = int(round((p2[0] - p1[0]) / 10.0))
                dy = int(round((p2[1] - p1[1]) / 10.0))
                candidate_pairs.append(((int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (dx, dy)))

    if not candidate_pairs:
        return {"cluster_matches": 0, "on_photo": False, "on_text": False}, vis

    photo_box = template.regions["photo"].to_pixels(w, h) if "photo" in template.regions else None
    text_boxes = [
        template.regions[k].to_pixels(w, h)
        for k in ("name", "id_number")
        if k in template.regions
    ]

    def _in_box(pt: tuple[int, int], box: tuple[int, int, int, int]) -> bool:
        return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]

    # Inspect all significant displacement clusters (avoid a background pattern hiding a photo clone)
    shift_counts = Counter(p[2] for p in candidate_pairs)
    significant_clusters: list[list[tuple[tuple[int, int], tuple[int, int]]]] = []
    seen_shifts: set[tuple[int, int]] = set()
    for shift, _ in shift_counts.most_common(10):
        if any(abs(shift[0] - s[0]) <= 1 and abs(shift[1] - s[1]) <= 1 for s in seen_shifts):
            continue
        cluster = [
            (p1, p2)
            for p1, p2, s in candidate_pairs
            if abs(s[0] - shift[0]) <= 1 and abs(s[1] - shift[1]) <= 1
        ]
        if len(cluster) >= config.COPY_MOVE_MIN_MATCHES_WARN:
            seen_shifts.add(shift)
            significant_clusters.append(cluster)

    on_photo = False
    on_text = False
    max_cluster_len = 0
    for cluster in significant_clusters:
        max_cluster_len = max(max_cluster_len, len(cluster))
        photo_hits = 0
        text_hits = 0
        for p1, p2 in cluster:
            cv2.circle(vis, p1, 5, (0, 0, 255), -1)
            cv2.circle(vis, p2, 5, (0, 165, 255), -1)
            cv2.line(vis, p1, p2, (0, 255, 255), 1, cv2.LINE_AA)
            if photo_box and (_in_box(p1, photo_box) or _in_box(p2, photo_box)):
                photo_hits += 1
            if any(_in_box(p1, tb) or _in_box(p2, tb) for tb in text_boxes):
                text_hits += 1
        if photo_hits >= 4:
            on_photo = True
        if text_hits >= 4:
            on_text = True

    # Dedicated SIFT scan inside the photo region so high-contrast card text never starves portrait keypoints
    if not on_photo and photo_box is not None:
        px1, py1, px2, py2 = photo_box
        photo_crop = gray[py1:py2, px1:px2]
        if photo_crop.size > 0:
            p_sift = cv2.SIFT_create(nfeatures=500, contrastThreshold=0.035, edgeThreshold=10)
            pkps, pdes = p_sift.detectAndCompute(photo_crop, None)
            if pdes is not None and len(pkps) >= 10:
                p_knn = bf.knnMatch(pdes, pdes, k=6)
                p_pairs: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
                for matches in p_knn:
                    if not matches:
                        continue
                    qi = matches[0].queryIdx
                    kp1 = pkps[qi]
                    for m in matches:
                        if m.trainIdx <= qi:
                            continue
                        kp2 = pkps[m.trainIdx]
                        dist = float(np.hypot(kp1.pt[0] - kp2.pt[0], kp1.pt[1] - kp2.pt[1]))
                        if dist < 24.0:
                            continue
                        ang_diff = abs((kp1.angle - kp2.angle + 180.0) % 360.0 - 180.0)
                        size_diff = abs(kp1.size - kp2.size) / max(kp1.size, kp2.size, 1e-4)
                        if m.distance <= 42.0 and ang_diff <= 10.0 and size_diff <= 0.20:
                            dx = int(round((kp2.pt[0] - kp1.pt[0]) / 10.0))
                            dy = int(round((kp2.pt[1] - kp1.pt[1]) / 10.0))
                            p_pairs.append(
                                (
                                    (px1 + int(kp1.pt[0]), py1 + int(kp1.pt[1])),
                                    (px1 + int(kp2.pt[0]), py1 + int(kp2.pt[1])),
                                    (dx, dy),
                                )
                            )
                if p_pairs:
                    p_counts = Counter(p[2] for p in p_pairs)
                    top_shift, _ = p_counts.most_common(1)[0]
                    p_cluster = [
                        (p1, p2)
                        for p1, p2, s in p_pairs
                        if abs(s[0] - top_shift[0]) <= 1 and abs(s[1] - top_shift[1]) <= 1
                    ]
                    if len(p_cluster) >= config.COPY_MOVE_MIN_MATCHES_WARN:
                        on_photo = True
                        max_cluster_len = max(max_cluster_len, len(p_cluster))
                        for p1, p2 in p_cluster:
                            cv2.circle(vis, p1, 5, (0, 0, 255), -1)
                            cv2.circle(vis, p2, 5, (0, 165, 255), -1)
                            cv2.line(vis, p1, p2, (0, 255, 255), 1, cv2.LINE_AA)

    return {
        "cluster_matches": max_cluster_len,
        "on_photo": on_photo,
        "on_text": on_text,
    }, vis


def _measure_photo_edge_discontinuity(
    warped_bgr: np.ndarray,
    template: CardTemplate,
    ref_bgr: Optional[np.ndarray] = None,
) -> float:
    """Measure abnormal edge discontinuity / pasting seam intensity along the photo border ring."""
    if "photo" not in template.regions:
        return 0.0
    h, w = warped_bgr.shape[:2]
    x1, y1, x2, y2 = template.regions["photo"].to_pixels(w, h)

    def _raw_seam(img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        pad = 4
        if x1 < pad or y1 < pad or x2 + pad >= w or y2 + pad >= h:
            return 0.0
        top_step = np.abs(gray[y1 - 2, x1 + 6 : x2 - 6] - gray[y1 + 2, x1 + 6 : x2 - 6])
        bot_step = np.abs(gray[y2 + 2, x1 + 6 : x2 - 6] - gray[y2 - 2, x1 + 6 : x2 - 6])
        left_step = np.abs(gray[y1 + 6 : y2 - 6, x1 - 2] - gray[y1 + 6 : y2 - 6, x1 + 2])
        right_step = np.abs(gray[y1 + 6 : y2 - 6, x2 + 2] - gray[y1 + 6 : y2 - 6, x2 - 2])
        edge_median = float(np.median(np.concatenate([top_step, bot_step, left_step, right_step])))
        grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        grad_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        seam_strength = (
            np.mean(grad_y[y1 - 2 : y1 + 3, x1 + 6 : x2 - 6])
            + np.mean(grad_y[y2 - 2 : y2 + 3, x1 + 6 : x2 - 6])
            + np.mean(grad_x[y1 + 6 : y2 - 6, x1 - 2 : x1 + 3])
            + np.mean(grad_x[y1 + 6 : y2 - 6, x2 - 2 : x2 + 3])
        ) / 4.0
        return float(0.4 * edge_median + 0.15 * seam_strength)

    test_seam = _raw_seam(warped_bgr)
    if ref_bgr is not None:
        ref_seam = _raw_seam(ref_bgr)
        # Excess seam intensity above the registered template's normal printed photo frame
        return max(0.0, test_seam - ref_seam)
    return max(0.0, test_seam - 35.0)


def check_tampering(
    warped_bgr: np.ndarray,
    template: CardTemplate,
    ref_bgr: Optional[np.ndarray] = None,
) -> tuple[CheckResult, np.ndarray, np.ndarray, set[str]]:
    """Check 5: ELA, noise inconsistency, copy-move detection, and photo border discontinuities."""
    h, w = warped_bgr.shape[:2]
    ela_map, ela_vis = _compute_ela(warped_bgr)
    noise_map = _compute_noise_map(warped_bgr)
    cm_info, cm_vis = _detect_copy_move(warped_bgr, template)
    photo_seam_score = _measure_photo_edge_discontinuity(warped_bgr, template, ref_bgr=ref_bgr)

    # Background baseline (exclude photo, id_number, qr_barcode, logo)
    bg_mask = np.ones((h, w), dtype=bool)
    for key in ("photo", "id_number", "name", "qr_barcode", "logo"):
        if key in template.regions:
            x1, y1, x2, y2 = template.regions[key].to_pixels(w, h)
            bg_mask[y1:y2, x1:x2] = False

    bg_ela = max(float(np.mean(ela_map[bg_mask])), 0.6)
    bg_noise = max(float(np.mean(noise_map[bg_mask])), 0.6)

    def _region_ratios(key: str) -> tuple[float, float]:
        if key not in template.regions:
            return 1.0, 1.0
        x1, y1, x2, y2 = template.regions[key].to_pixels(w, h)
        r_ela = float(np.mean(ela_map[y1:y2, x1:x2]))
        r_noise = float(np.mean(noise_map[y1:y2, x1:x2]))
        return r_ela / bg_ela, r_noise / bg_noise

    ela_photo_ratio, noise_photo_ratio = _region_ratios("photo")
    ela_id_ratio, noise_id_ratio = _region_ratios("id_number")
    ela_name_ratio, noise_name_ratio = _region_ratios("name")

    # Local high-ELA hotspot ratio in photo/ID (95th percentile vs background 95th percentile)
    bg_ela_p95 = max(float(np.percentile(ela_map[bg_mask], 95)), 1.2)
    photo_ela_p95_ratio = 1.0
    if "photo" in template.regions:
        px1, py1, px2, py2 = template.regions["photo"].to_pixels(w, h)
        photo_ela_p95_ratio = float(np.percentile(ela_map[py1:py2, px1:px2], 95)) / bg_ela_p95

    id_ela_p95_ratio = 1.0
    if "id_number" in template.regions:
        ix1, iy1, ix2, iy2 = template.regions["id_number"].to_pixels(w, h)
        id_ela_p95_ratio = float(np.percentile(ela_map[iy1:iy2, ix1:ix2], 95)) / bg_ela_p95

    score = 100.0
    hard_fail = False
    flagged: set[str] = set()
    issues: list[str] = []

    # Copy-move evaluation
    cm_matches = cm_info["cluster_matches"]
    if cm_info["on_photo"] and cm_matches >= config.COPY_MOVE_MIN_MATCHES_WARN:
        hard_fail = True
        score = 0.0
        flagged.add("photo")
        issues.append(f"Copy-move cloning detected on the photo region ({cm_matches} clustered matches)")
    elif cm_matches >= config.COPY_MOVE_MIN_MATCHES_FAIL:
        score -= 40.0
        if cm_info["on_text"]:
            flagged.add("id_number")
        issues.append(f"Copy-move duplicated patch detected ({cm_matches} clustered matches)")
    elif cm_matches >= config.COPY_MOVE_MIN_MATCHES_WARN:
        score -= 18.0
        issues.append(f"Minor repeated feature cluster ({cm_matches} matches)")

    # Photo ELA & noise & seam checks
    photo_ela_signal = max(ela_photo_ratio, photo_ela_p95_ratio)
    if photo_ela_signal >= config.ELA_REGION_ANOMALY_FAIL:
        score -= 35.0
        flagged.add("photo")
        issues.append(f"Strong ELA compression anomaly in photo region ({photo_ela_signal:.2f}x background)")
    elif photo_ela_signal >= config.ELA_REGION_ANOMALY_WARN:
        score -= 18.0
        flagged.add("photo")
        issues.append(f"Elevated ELA error level in photo region ({photo_ela_signal:.2f}x background)")

    if noise_photo_ratio >= config.NOISE_ANOMALY_FAIL or noise_photo_ratio <= (1.0 / config.NOISE_ANOMALY_FAIL):
        score -= 22.0
        flagged.add("photo")
        issues.append(f"Photo noise level ({noise_photo_ratio:.2f}x) diverges sharply from card background")
    elif noise_photo_ratio >= config.NOISE_ANOMALY_WARN or noise_photo_ratio <= (1.0 / config.NOISE_ANOMALY_WARN):
        score -= 10.0
        issues.append(f"Noticeable noise difference in photo region ({noise_photo_ratio:.2f}x background)")

    if photo_seam_score >= config.PHOTO_EDGE_STEP_FAIL:
        score -= 30.0
        flagged.add("photo")
        issues.append(f"Sharp edge discontinuity around photo border (seam score={photo_seam_score:.1f}) — pasted-photo signal")
    elif photo_seam_score >= config.PHOTO_EDGE_STEP_WARN:
        score -= 14.0
        flagged.add("photo")
        issues.append(f"Elevated edge transition around photo boundary (seam score={photo_seam_score:.1f})")

    # ID number / name ELA & noise checks
    id_ela_signal = max(ela_id_ratio, id_ela_p95_ratio)
    if id_ela_signal >= config.ELA_REGION_ANOMALY_FAIL:
        score -= 30.0
        flagged.add("id_number")
        issues.append(f"ELA anomaly in ID number block ({id_ela_signal:.2f}x background) suggests localized text edit")
    elif id_ela_signal >= config.ELA_REGION_ANOMALY_WARN:
        score -= 15.0
        flagged.add("id_number")
        issues.append(f"Elevated ELA error level in ID number block ({id_ela_signal:.2f}x background)")

    if noise_id_ratio >= config.NOISE_ANOMALY_FAIL or noise_id_ratio <= (1.0 / config.NOISE_ANOMALY_FAIL):
        score -= 18.0
        flagged.add("id_number")
        issues.append(f"Noise inconsistency in ID number region ({noise_id_ratio:.2f}x background)")

    if max(ela_name_ratio, noise_name_ratio) >= config.ELA_REGION_ANOMALY_FAIL:
        score -= 15.0
        flagged.add("name")
        issues.append("Localized ELA/noise anomaly in cardholder name region")

    score = max(0.0, min(100.0, score))
    if hard_fail:
        status = "FAIL"
    elif score >= 80.0:
        status = "PASS"
    elif score >= 50.0:
        status = "WARN"
    else:
        status = "FAIL"

    if not issues:
        reason = (
            f"Consistent ELA and noise levels across photo ({ela_photo_ratio:.2f}x) and ID ({ela_id_ratio:.2f}x) "
            f"regions; no copy-move cloning or pasted photo border seam detected."
        )
    else:
        reason = "; ".join(issues) + "."

    result = CheckResult(
        name="Tampering & Forensics (ELA / Noise / Copy-Move)",
        key="tamper",
        score=score,
        status=status,
        reason=reason,
        hard_fail=hard_fail,
        details={
            "ela_photo_ratio": round(ela_photo_ratio, 2),
            "ela_photo_p95_ratio": round(photo_ela_p95_ratio, 2),
            "ela_id_ratio": round(ela_id_ratio, 2),
            "ela_id_p95_ratio": round(id_ela_p95_ratio, 2),
            "noise_photo_ratio": round(noise_photo_ratio, 2),
            "noise_id_ratio": round(noise_id_ratio, 2),
            "photo_seam_score": round(photo_seam_score, 1),
            "copy_move_matches": cm_matches,
            "copy_move_on_photo": cm_info["on_photo"],
        },
    )
    return result, ela_vis, cm_vis, flagged


def check_hologram(
    warped_bgr: np.ndarray,
    template: CardTemplate,
    warped_second_angle_bgr: Optional[np.ndarray] = None,
) -> CheckResult:
    """Check 8: Hologram / security feature check (never guesses on a single static image)."""
    if "hologram" not in template.regions:
        return CheckResult(
            name="Hologram / Security Feature",
            key="hologram",
            score=75.0,
            status="CANNOT VERIFY",
            reason="No hologram region configured in template.",
            details={"single_image_only": warped_second_angle_bgr is None},
        )

    holo_crop = crop_region(warped_bgr, template.regions["hologram"])
    hsv = cv2.cvtColor(holo_crop, cv2.COLOR_BGR2HSV)
    hue_std = float(np.std(hsv[:, :, 0]))
    specular_pct = float(np.mean((hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 45))) * 100.0

    # Strict rule: never fake confidence on a single static photo
    if warped_second_angle_bgr is None:
        return CheckResult(
            name="Hologram / Security Feature",
            key="hologram",
            score=75.0,
            status="CANNOT VERIFY",
            reason=(
                f"Cannot verify hologram from a single static image (hue spread={hue_std:.1f}, "
                f"specular highlights={specular_pct:.1f}%). Provide a second tilted photo or inspect physically."
            ),
            details={
                "single_image_only": True,
                "hue_std": round(hue_std, 1),
                "specular_pct": round(specular_pct, 2),
            },
        )

    holo_2 = crop_region(warped_second_angle_bgr, template.regions["hologram"])
    hsv2 = cv2.cvtColor(holo_2, cv2.COLOR_BGR2HSV)
    hue_shift = float(np.mean(np.abs(hsv[:, :, 0].astype(np.float32) - hsv2[:, :, 0].astype(np.float32))))
    val_diff = float(np.mean(np.abs(hsv[:, :, 2].astype(np.float32) - hsv2[:, :, 2].astype(np.float32))))

    if hue_shift > 12.0 or (val_diff > 18.0 and hue_std > 14.0):
        score = 92.0
        status = "PASS"
        reason = (
            f"Multi-angle shift detected in hologram zone (hue shift={hue_shift:.1f}, "
            f"specular/value shift={val_diff:.1f})."
        )
    else:
        score = 35.0
        status = "FAIL"
        reason = (
            f"Hologram zone appears static across angles (hue shift={hue_shift:.1f}, "
            f"value shift={val_diff:.1f}) — likely printed/flat imitation."
        )

    return CheckResult(
        name="Hologram / Security Feature",
        key="hologram",
        score=score,
        status=status,
        reason=reason,
        details={
            "single_image_only": False,
            "hue_std": round(hue_std, 1),
            "specular_pct": round(specular_pct, 2),
            "hue_shift_between_angles": round(hue_shift, 1),
            "value_shift_between_angles": round(val_diff, 1),
        },
    )
