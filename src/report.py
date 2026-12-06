"""In-memory JSON and PDF report generation (no persistent storage of user uploads)."""

from __future__ import annotations

import datetime
import json
from typing import Any

from fpdf import FPDF

import config
from src.scoring import VerificationReport


def _ascii_safe(text: str) -> str:
    """Sanitize text for standard Latin-1 PDF fonts."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


def build_json_report(report: VerificationReport) -> str:
    """Serialize verification report to formatted JSON string."""
    payload: dict[str, Any] = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "disclaimer": config.DISCLAIMER_TEXT,
        "verdict": report.verdict,
        "overall_score": report.overall_score,
        "hard_fail_triggered": report.hard_fail_triggered,
        "hard_fail_reasons": report.hard_fail_reasons,
        "top_reasons": report.top_reasons,
        "bucket_scores": report.bucket_scores,
        "weights": config.SCORE_WEIGHTS,
        "extracted_ocr": {
            "name": report.ocr_data.get("name", ""),
            "id_number": report.ocr_data.get("id_number", ""),
            "expiry_date": report.ocr_data.get("expiry_date", ""),
            "engine": report.ocr_data.get("engine", ""),
        },
        "decoded_qr": report.qr_data.get("payload"),
        "checks": [c.to_dict() for c in report.checks],
    }
    return json.dumps(payload, indent=2)


def build_pdf_report(report: VerificationReport) -> bytes:
    """Generate a concise PDF screening report in memory."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Campus ID Card Screening Report", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.cell(0, 6, f"Generated: {ts}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(120, 40, 40)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 5, _ascii_safe(config.DISCLAIMER_TEXT))
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    # Verdict box
    if report.verdict == "GENUINE":
        pdf.set_fill_color(220, 248, 226)
        pdf.set_text_color(20, 110, 40)
    elif report.verdict == "SUSPICIOUS":
        pdf.set_fill_color(255, 243, 205)
        pdf.set_text_color(150, 95, 0)
    else:
        pdf.set_fill_color(253, 224, 224)
        pdf.set_text_color(170, 20, 20)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(
        0,
        11,
        f"VERDICT: {report.verdict}   |   Confidence Score: {report.overall_score:.1f} / 100",
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    # Extracted fields
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Extracted Identity Fields", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    ocr_name = report.ocr_data.get("name", "") or "N/A"
    ocr_id = report.ocr_data.get("id_number", "") or "N/A"
    ocr_exp = report.ocr_data.get("expiry_date", "") or report.ocr_data.get("expiry_raw", "") or "N/A"
    qr_payload = report.qr_data.get("payload") or {}
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        pdf.epw,
        6,
        _ascii_safe(
            f"OCR Name: {ocr_name} | OCR ID: {ocr_id} | OCR Expiry: {ocr_exp}\n"
            f"QR Payload: {json.dumps(qr_payload) if qr_payload else 'Not decoded'}"
        ),
    )
    pdf.ln(3)

    # Top reasons
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Key Screening Reasons", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for idx, reason in enumerate(report.top_reasons, start=1):
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5.5, _ascii_safe(f"{idx}. {reason}"))
    pdf.ln(3)

    # Detailed checks
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Detailed Check Breakdown", new_x="LMARGIN", new_y="NEXT")
    for c in report.checks:
        pdf.set_font("Helvetica", "B", 10)
        hf = " [HARD FAIL]" if c.hard_fail else ""
        pdf.set_x(pdf.l_margin)
        pdf.cell(
            pdf.epw,
            6,
            _ascii_safe(f"{c.name} - {c.status}{hf} ({c.score:.1f}/100)"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_font("Helvetica", "", 9)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, _ascii_safe(f"   {c.reason}"))
        pdf.ln(1)

    return bytes(pdf.output())
