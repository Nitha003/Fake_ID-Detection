# Campus ID Card Tamper & Forgery Screener

A classical computer-vision screening prototype that analyzes photos or scans of campus/institution ID cards and classifies them as **GENUINE**, **SUSPICIOUS**, or **FAKE**, with plain-English explanations and forensic heatmaps.

> **Disclaimer:** Screening aid only. Escalate **SUSPICIOUS** or **FAKE** cards to a human officer. No uploaded card images or personal data are stored beyond the active session.

## Project Structure

```text
fake_id/
├── app.py                        # Streamlit UI (Screen ID Card + Register Template)
├── config.py                     # CR80 constants, scoring weights, forensic thresholds
├── requirements.txt              # Python dependencies
├── README.md                     # Setup, usage, and known limitations
├── data/
│   ├── registry.csv              # Sample synthetic student registry
│   ├── template.json             # Registered card template & region coordinates
│   ├── template_ref.png          # Reference image of genuine template
│   └── test_cards/               # 6 generated synthetic test cards
├── scripts/
│   ├── generate_test_cards.py    # Generates template + 6 synthetic test cards
│   └── verify_e2e.py             # Runs end-to-end verification across all 6 test cards
└── src/
    ├── models.py                 # Dataclasses (RegionBox, CheckResult, CardTemplate)
    ├── template_manager.py       # Template JSON/reference I/O and region overlays
    ├── card_detector.py          # Check 1: Contour detection, perspective warp, CR80 ratio
    ├── ocr_checker.py            # Check 6: OCR extraction, regex/expiry & glyph consistency
    ├── qr_checker.py             # Check 7: QR/barcode decoding & registry cross-check
    ├── forensics.py              # Checks 2, 3, 4, 5, 8: SSIM/ORB, FFT moire, ELA, noise, copy-move, hologram
    ├── scoring.py                # Weighted aggregation, hard-fail rules, top 3-5 reasons
    ├── pipeline.py               # End-to-end 8-check orchestrator
    └── report.py                 # In-memory JSON and PDF report generator
```

## Setup & Run Instructions

1. **Create a virtual environment and install dependencies (Python 3.11):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *Note:* The app automatically uses `pytesseract` if the Tesseract OCR binary is installed on your machine, and falls back to `RapidOCR` (`rapidocr-onnxruntime`) or `EasyOCR` otherwise.

2. **Generate the default template and 6 synthetic test cards:**
   ```bash
   python scripts/generate_test_cards.py
   ```

3. **Run end-to-end CLI verification (optional):**
   ```bash
   python scripts/verify_e2e.py
   ```

4. **Launch the Streamlit web app:**
   ```bash
   streamlit run app.py
   ```

## Scoring & Hard-Fail Rules

- **Weighted Score (configurable in `config.py`):**
  - Template & layout match: `20`
  - Tampering & forensics: `25`
  - QR / OCR consistency: `25`
  - Print quality & photocopy/screen checks: `15`
  - Card geometry: `10`
  - Hologram / security feature: `5`
- **Hard Fails (immediately force `FAKE`):**
  - QR payload does not match printed OCR data
  - Card ID number is not found in the student registry (when registry check is enabled)
  - Copy-move cloning detected on the photo region
- **Verdict Thresholds:**
  - `>= 80`: **GENUINE**
  - `50 - 79`: **SUSPICIOUS**
  - `< 50`: **FAKE**

## Known Limitations

- **A photo can't verify UV ink, microprinting, laser engraving or chip data.** Physical security layers beyond visible-light photography require specialized hardware readers or manual UV/magnifier inspection.
- **A genuine card in the wrong hands will still pass, so pair this with a face check or a registry lookup in production.** Possessing an authentic, untampered card does not prove the presenter is the rightful cardholder.
- **Single-photo hologram check:** Optical variable devices (OVDs) / holograms shift appearance under changing light angles; when only a single static photo is provided, the tool reports `"CANNOT VERIFY"` rather than guessing.
- **Lighting & camera artifacts:** Heavy glare, extreme compression, or low-light motion blur from low-end webcams can degrade OCR and ELA signals.
