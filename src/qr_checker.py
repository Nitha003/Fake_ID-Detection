"""Check 7: QR/barcode decoding, OCR cross-check, and optional CSV registry lookup."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd

import config
from src.models import CardTemplate, CheckResult
from src.ocr_checker import string_similarity
from src.template_manager import crop_region


def _decode_with_backends(img_bgr: np.ndarray) -> list[dict[str, str]]:
    """Try pyzbar and OpenCV QRCodeDetector on raw and upscaled/thresholded variants."""
    decoded: list[dict[str, str]] = []
    if img_bgr.size == 0:
        return decoded

    variants = [img_bgr]
    up = cv2.resize(img_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    variants.append(up)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR))

    # 1. Try pyzbar (supports QR + 1D barcodes)
    try:
        from pyzbar.pyzbar import decode as pyzbar_decode

        for var in variants:
            res = pyzbar_decode(var)
            for item in res:
                raw = item.data.decode("utf-8", errors="replace").strip()
                if raw:
                    decoded.append({"payload": raw, "format": item.type, "decoder": "pyzbar"})
            if decoded:
                return decoded
    except Exception:
        pass

    # 2. Fallback: OpenCV QRCodeDetector
    detector = cv2.QRCodeDetector()
    for var in variants:
        data, _, _ = detector.detectAndDecode(var)
        if data and data.strip():
            decoded.append({"payload": data.strip(), "format": "QRCODE", "decoder": "opencv"})
            return decoded

    return decoded


def _parse_qr_payload(raw_payload: str) -> dict[str, str]:
    """Parse structured or plain QR payload into {id_number, name, expiry}."""
    parsed = {"raw": raw_payload, "id_number": "", "name": "", "expiry": ""}

    # Try JSON
    if raw_payload.startswith("{"):
        try:
            obj = json.loads(raw_payload)
            parsed["id_number"] = str(obj.get("id") or obj.get("id_number") or obj.get("student_id") or "").strip().upper()
            parsed["name"] = str(obj.get("name") or obj.get("full_name") or "").strip()
            parsed["expiry"] = str(obj.get("exp") or obj.get("expiry") or obj.get("expiry_date") or "").strip()
            return parsed
        except json.JSONDecodeError:
            pass

    # Try pipe-separated or semicolon-separated
    if "|" in raw_payload or ";" in raw_payload:
        sep = "|" if "|" in raw_payload else ";"
        parts = [p.strip() for p in raw_payload.split(sep)]
        for part in parts:
            if ":" in part:
                k, v = part.split(":", 1)
                kl = k.strip().lower()
                if kl in ("id", "id_number", "student_id"):
                    parsed["id_number"] = v.strip().upper()
                elif kl in ("name", "full_name"):
                    parsed["name"] = v.strip()
                elif kl in ("exp", "expiry", "valid"):
                    parsed["expiry"] = v.strip()
        if not parsed["id_number"] and len(parts) >= 1:
            parsed["id_number"] = parts[0].upper()
        if not parsed["name"] and len(parts) >= 2:
            parsed["name"] = parts[1]
        if not parsed["expiry"] and len(parts) >= 3:
            parsed["expiry"] = parts[2]
        return parsed

    # Plain ID string fallback
    m = re.search(r"[A-Z]{2,4}\d{5,9}", raw_payload.upper())
    if m:
        parsed["id_number"] = m.group(0)
    return parsed


def load_registry(registry_path: Path = config.REGISTRY_PATH) -> Optional[pd.DataFrame]:
    """Load optional CSV student registry if available."""
    if not registry_path.exists():
        return None
    df = pd.read_csv(registry_path, dtype=str).fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def run_qr_and_registry_check(
    warped_bgr: np.ndarray,
    template: CardTemplate,
    ocr_data: dict[str, Any],
    registry_df: Optional[pd.DataFrame] = None,
) -> tuple[dict[str, Any], CheckResult]:
    """Run Check 7: Decode QR/barcode, cross-check against OCR, and optionally verify registry."""
    qr_box = template.regions.get("qr_barcode")
    codes: list[dict[str, str]] = []
    if qr_box is not None:
        qr_crop = crop_region(warped_bgr, qr_box, pad_px=12)
        codes = _decode_with_backends(qr_crop)

    if not codes:
        codes = _decode_with_backends(warped_bgr)

    if not codes:
        return (
            {"decoded": False, "payload": None},
            CheckResult(
                name="QR / Barcode & Registry Cross-Check",
                key="qr_cross_check",
                score=25.0,
                status="FAIL",
                reason="No readable QR code or barcode could be decoded from the card.",
                hard_fail=False,
                details={"decoded": False},
            ),
        )

    code_info = codes[0]
    parsed = _parse_qr_payload(code_info["payload"])
    qr_id = re.sub(r"[^A-Z0-9]", "", parsed["id_number"].upper())
    ocr_id = re.sub(r"[^A-Z0-9]", "", str(ocr_data.get("id_number", "")).upper())
    qr_name = parsed["name"]
    ocr_name = str(ocr_data.get("name", ""))

    hard_fail = False
    reasons: list[str] = []
    score = 100.0

    # 1. Cross-check ID number (HARD FAIL on mismatch)
    if qr_id and ocr_id:
        if qr_id != ocr_id:
            hard_fail = True
            score = 0.0
            reasons.append(
                f"ID number on card ({ocr_id}) does not match the QR payload ({qr_id})"
            )
    elif qr_id and not ocr_id:
        score -= 30.0
        reasons.append(f"QR decoded ID '{qr_id}' but printed ID text could not be read reliably")

    # 2. Cross-check Name (HARD FAIL if strongly divergent)
    name_sim = string_similarity(ocr_name, qr_name) if (ocr_name and qr_name) else 1.0
    if qr_name and ocr_name:
        if name_sim < 0.72:
            hard_fail = True
            score = 0.0
            reasons.append(
                f"Name on card ('{ocr_name}') does not match QR payload ('{qr_name}')"
            )
        elif name_sim < 0.88:
            score -= 12.0
            reasons.append(
                f"Minor OCR difference between printed name ('{ocr_name}') and QR name ('{qr_name}')"
            )

    # 3. Cross-check Expiry if both present
    qr_exp = parsed.get("expiry", "")
    ocr_exp = str(ocr_data.get("expiry_date", "") or ocr_data.get("expiry_raw", ""))
    if qr_exp and ocr_exp:
        qr_digits = re.sub(r"\D", "", qr_exp)
        ocr_digits = re.sub(r"\D", "", ocr_exp)
        if qr_digits and ocr_digits and qr_digits != ocr_digits:
            score -= 20.0
            reasons.append(f"Printed expiry ({ocr_exp}) differs from QR expiry ({qr_exp})")

    # 4. Optional Student Registry CSV verification
    registry_status = "not_checked"
    lookup_id = ocr_id or qr_id
    if registry_df is not None and not registry_df.empty:
        id_col = "id_number" if "id_number" in registry_df.columns else registry_df.columns[0]
        matches = registry_df[registry_df[id_col].str.upper().str.strip() == lookup_id]
        if matches.empty:
            hard_fail = True
            score = 0.0
            registry_status = "unknown_id"
            reasons.append(
                f"ID number '{lookup_id or 'UNKNOWN'}' was not found in the student registry"
            )
        else:
            row = matches.iloc[0]
            reg_name = str(row.get("full_name") or row.get("name") or "").strip()
            reg_state = str(row.get("status") or "active").strip().lower()
            if reg_name and (ocr_name or qr_name):
                check_name = qr_name or ocr_name
                if string_similarity(check_name, reg_name) < 0.75:
                    hard_fail = True
                    score = 0.0
                    registry_status = "name_mismatch"
                    reasons.append(
                        f"Cardholder name ('{check_name}') does not match registry record ('{reg_name}') for ID {lookup_id}"
                    )
                elif reg_state not in ("active", "valid", "enrolled", ""):
                    hard_fail = True
                    score = 0.0
                    registry_status = f"status_{reg_state}"
                    reasons.append(f"Registry status for ID {lookup_id} is '{reg_state}' (not active)")
                else:
                    registry_status = "verified"
            else:
                registry_status = "verified"

    score = max(0.0, min(100.0, score))

    if hard_fail:
        status = "FAIL"
        reason = "; ".join(reasons) + "."
    elif reasons:
        status = "WARN" if score >= 50.0 else "FAIL"
        reason = "; ".join(reasons) + "."
    else:
        status = "PASS"
        reg_note = " and verified against student registry" if registry_status == "verified" else ""
        reason = (
            f"Decoded {code_info['format']} via {code_info['decoder']}: "
            f"ID ({qr_id}) and Name ({qr_name or 'N/A'}) match printed OCR text{reg_note}."
        )

    details = {
        "decoded": True,
        "format": code_info["format"],
        "decoder": code_info["decoder"],
        "payload": parsed,
        "name_similarity": round(name_sim, 3),
        "registry_status": registry_status,
    }

    return details, CheckResult(
        name="QR / Barcode & Registry Cross-Check",
        key="qr_cross_check",
        score=score,
        status=status,
        reason=reason,
        hard_fail=hard_fail,
        details=details,
    )
