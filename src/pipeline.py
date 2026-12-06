"""End-to-end ID card screening pipeline orchestrating all 8 checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.card_detector import detect_and_warp_card
from src.forensics import (
    check_hologram,
    check_photocopy_screen,
    check_print_quality,
    check_tampering,
    check_template_match,
)
from src.models import CardTemplate
from src.ocr_checker import run_ocr_check
from src.qr_checker import run_qr_and_registry_check
from src.scoring import VerificationReport, compute_verdict
from src.template_manager import draw_regions_overlay, load_template_reference


@dataclass
class PipelineOutput:
    """Visual artifacts plus structured verification report."""

    warped_card_bgr: np.ndarray
    overlay_card_bgr: np.ndarray
    ela_heatmap_bgr: np.ndarray
    copymove_vis_bgr: np.ndarray
    report: VerificationReport


def run_verification_pipeline(
    image_bgr: np.ndarray,
    template: CardTemplate,
    registry_df: Optional[pd.DataFrame] = None,
    second_angle_bgr: Optional[np.ndarray] = None,
) -> PipelineOutput:
    """Execute all 8 verification checks and return visuals + VerificationReport."""
    # Check 1: Card detection & geometry
    warped_bgr, geom_check, geom_meta = detect_and_warp_card(
        image_bgr, expected_ratio=template.aspect_ratio
    )

    warped_second = None
    if second_angle_bgr is not None:
        warped_second, _, _ = detect_and_warp_card(
            second_angle_bgr, expected_ratio=template.aspect_ratio
        )

    # Check 2: Template & layout match
    ref_bgr = load_template_reference(template)
    tmpl_check = check_template_match(warped_bgr, ref_bgr, template)

    # Check 3: Print quality & moire
    print_check = check_print_quality(
        warped_bgr,
        source_width_px=geom_meta["source_width_px"],
        source_height_px=geom_meta["source_height_px"],
    )

    # Check 4: Photocopy / screen capture
    photocopy_check = check_photocopy_screen(warped_bgr, template, print_check.details, ref_bgr=ref_bgr)

    # Check 5: Tampering / forensics (ELA, noise, copy-move, photo seam)
    tamper_check, ela_vis, cm_vis, flagged_regions = check_tampering(warped_bgr, template, ref_bgr=ref_bgr)

    # Check 6: OCR consistency
    ocr_data, ocr_check = run_ocr_check(warped_bgr, template)

    # Check 7: QR / barcode & registry cross-check
    qr_data, qr_check = run_qr_and_registry_check(
        warped_bgr, template, ocr_data, registry_df=registry_df
    )
    if qr_check.hard_fail:
        flagged_regions.add("qr_barcode")
        if "does not match" in qr_check.reason or "not found" in qr_check.reason:
            flagged_regions.add("id_number")

    # Check 8: Hologram / security feature
    holo_check = check_hologram(warped_bgr, template, warped_second_angle_bgr=warped_second)

    checks = [
        geom_check,
        tmpl_check,
        print_check,
        photocopy_check,
        tamper_check,
        ocr_check,
        qr_check,
        holo_check,
    ]
    report = compute_verdict(checks, ocr_data, qr_data)
    overlay_bgr = draw_regions_overlay(warped_bgr, template.regions, flagged_regions=flagged_regions)

    return PipelineOutput(
        warped_card_bgr=warped_bgr,
        overlay_card_bgr=overlay_bgr,
        ela_heatmap_bgr=ela_vis,
        copymove_vis_bgr=cm_vis,
        report=report,
    )
