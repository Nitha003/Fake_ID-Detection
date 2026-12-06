"""End-to-end verification script running all 6 synthetic test cards through the pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.pipeline import run_verification_pipeline
from src.qr_checker import load_registry
from src.report import build_json_report, build_pdf_report
from src.template_manager import load_template


def main() -> int:
    template = load_template()
    if template is None:
        print("ERROR: template.json not found. Run scripts/generate_test_cards.py first.")
        return 1

    registry_df = load_registry()
    expected_verdicts = {
        "01_genuine.png": "GENUINE",
        "02_fake_photo_swap.png": "FAKE",
        "03_fake_edited_id.png": "FAKE",
        "04_fake_photocopy.png": "FAKE",
        "05_fake_screen_capture.png": "FAKE",
        "06_fake_qr_mismatch.png": "FAKE",
    }

    failures = 0
    for filename, expected in expected_verdicts.items():
        path = config.TEST_CARDS_DIR / filename
        img = cv2.imread(str(path))
        if img is None:
            print(f"[MISSING] {filename}")
            failures += 1
            continue

        out = run_verification_pipeline(img, template, registry_df=registry_df)
        rep = out.report
        ok = rep.verdict == expected
        marker = "PASS" if ok else "MISMATCH"
        if not ok:
            failures += 1

        print(f"\n=== {filename} | Expected: {expected} | Got: {rep.verdict} ({rep.overall_score:.1f}/100) [{marker}] ===")
        print(f"  OCR: Name='{rep.ocr_data.get('name')}', ID='{rep.ocr_data.get('id_number')}', Exp='{rep.ocr_data.get('expiry_date')}'")
        print(f"  QR : {rep.qr_data.get('payload')}")
        for c in rep.checks:
            hf = " [HARD FAIL]" if c.hard_fail else ""
            print(f"  - {c.name}: {c.status}{hf} ({c.score:.1f}) -> {c.reason}")
        print("  Top reasons:")
        for r in rep.top_reasons:
            print(f"    * {r}")

        # Verify report generation works cleanly
        j = build_json_report(rep)
        p = build_pdf_report(rep)
        assert len(j) > 100 and len(p) > 500, "Report serialization failed"

    print(f"\nCompleted 6-card E2E verification with {failures} mismatches.")
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
