"""Weighted scoring, hard-fail rules, verdict classification, and top reasons extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config
from src.models import CheckResult


@dataclass
class VerificationReport:
    """Complete result of screening a single ID card."""

    verdict: str  # "GENUINE", "SUSPICIOUS", "FAKE"
    overall_score: float
    hard_fail_triggered: bool
    hard_fail_reasons: list[str]
    top_reasons: list[str]
    checks: list[CheckResult]
    ocr_data: dict[str, Any]
    qr_data: dict[str, Any]
    bucket_scores: dict[str, float]


def compute_verdict(
    checks: list[CheckResult],
    ocr_data: dict[str, Any],
    qr_data: dict[str, Any],
) -> VerificationReport:
    """Aggregate all 8 checks into weighted score, hard-fail checks, verdict, and top 3-5 reasons."""
    by_key = {c.key: c for c in checks}

    # Map the 8 checks into the 6 configured weight buckets (sum = 100)
    geom_score = by_key["geometry"].score if "geometry" in by_key else 50.0
    tmpl_score = by_key["template"].score if "template" in by_key else 50.0
    tamper_score = by_key["tamper"].score if "tamper" in by_key else 50.0
    holo_score = by_key["hologram"].score if "hologram" in by_key else 75.0

    # QR/OCR consistency bucket (25)
    ocr_s = by_key["ocr"].score if "ocr" in by_key else 50.0
    qr_s = by_key["qr_cross_check"].score if "qr_cross_check" in by_key else 50.0
    qr_ocr_score = 0.40 * ocr_s + 0.60 * qr_s

    # Print quality + photocopy/screen bucket (15)
    pq_s = by_key["print_quality"].score if "print_quality" in by_key else 50.0
    pc_s = by_key["photocopy"].score if "photocopy" in by_key else 50.0
    print_bucket_score = 0.50 * pq_s + 0.50 * pc_s

    bucket_scores = {
        "template": tmpl_score,
        "tamper": tamper_score,
        "qr_ocr": qr_ocr_score,
        "print_quality": print_bucket_score,
        "geometry": geom_score,
        "hologram": holo_score,
    }

    weights = config.SCORE_WEIGHTS
    total_weight = sum(weights.values()) or 100
    weighted_score = (
        sum(bucket_scores[k] * weights[k] for k in weights) / float(total_weight)
    )

    # Reproduction penalty: ensure clear B&W photocopies or strong screen-captures
    # cannot coast above the GENUINE threshold on layout/QR alone.
    pc_check = by_key.get("photocopy")
    pq_check = by_key.get("print_quality")
    if pc_check and pc_check.status == "FAIL":
        weighted_score -= 28.0
    elif pc_check and pc_check.status == "WARN":
        weighted_score -= 8.0
    if pq_check and pq_check.status == "FAIL":
        weighted_score -= 14.0

    # Severe forensic tampering (e.g., strong ELA + pasted photo border seam) should not coast as GENUINE/borderline
    tamper_check = by_key.get("tamper")
    if tamper_check and tamper_check.status == "FAIL" and not tamper_check.hard_fail:
        weighted_score -= 30.0

    overall_score = round(max(0.0, min(100.0, weighted_score)), 1)

    # Hard-fail evaluation
    hard_fail_reasons: list[str] = []
    for c in checks:
        if c.hard_fail:
            hard_fail_reasons.append(c.reason)

    hard_fail_triggered = len(hard_fail_reasons) > 0

    if hard_fail_triggered:
        verdict = "FAKE"
        overall_score = min(overall_score, 39.0)
    elif overall_score >= config.VERDICT_THRESHOLDS["genuine"]:
        verdict = "GENUINE"
    elif overall_score >= config.VERDICT_THRESHOLDS["suspicious"]:
        verdict = "SUSPICIOUS"
    else:
        verdict = "FAKE"

    # Build top 3-5 plain-English reasons (never output only a label)
    ordered_reasons: list[str] = []
    for r in hard_fail_reasons:
        ordered_reasons.append(f"[HARD FAIL] {r}")

    failed_checks = sorted(
        [c for c in checks if c.status == "FAIL" and not c.hard_fail],
        key=lambda x: x.score,
    )
    for c in failed_checks:
        ordered_reasons.append(f"[{c.name}] {c.reason}")

    warn_checks = sorted(
        [c for c in checks if c.status == "WARN"],
        key=lambda x: x.score,
    )
    for c in warn_checks:
        ordered_reasons.append(f"[{c.name}] {c.reason}")

    # Fill up to at least 3-5 reasons with informative passes / unverified notices
    for c in checks:
        if len(ordered_reasons) >= 5:
            break
        if c.status in ("PASS", "CANNOT VERIFY"):
            entry = f"[{c.name}] {c.reason}"
            if entry not in ordered_reasons:
                ordered_reasons.append(entry)

    top_reasons = ordered_reasons[:5]
    if len(top_reasons) < 3:
        for c in checks:
            entry = f"[{c.name}] {c.reason}"
            if entry not in top_reasons:
                top_reasons.append(entry)
            if len(top_reasons) >= 3:
                break

    return VerificationReport(
        verdict=verdict,
        overall_score=overall_score,
        hard_fail_triggered=hard_fail_triggered,
        hard_fail_reasons=hard_fail_reasons,
        top_reasons=top_reasons,
        checks=checks,
        ocr_data=ocr_data,
        qr_data=qr_data,
        bucket_scores={k: round(v, 1) for k, v in bucket_scores.items()},
    )
