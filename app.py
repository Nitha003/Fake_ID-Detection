"""Streamlit Web App: Campus ID Card Tamper & Forgery Screener."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from src.card_detector import detect_and_warp_card
from src.models import CardTemplate, RegionBox
from src.pipeline import run_verification_pipeline
from src.qr_checker import load_registry
from src.report import build_json_report, build_pdf_report
from src.template_manager import (
    default_regions,
    draw_regions_overlay,
    load_template,
    save_template,
)

st.set_page_config(
    page_title="Campus ID Card Screener",
    page_icon="🪪",
    layout="wide",
)

VERDICT_STYLES = {
    "GENUINE": ("#157347", "#d1e7dd", "#badbcc"),
    "SUSPICIOUS": ("#997404", "#fff3cd", "#ffecb5"),
    "FAKE": ("#b02a37", "#f8d7da", "#f5c2c7"),
}


def _decode_uploaded_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _render_verdict_badge(verdict: str, score: float, hard_fail: bool) -> None:
    fg, bg, border = VERDICT_STYLES.get(verdict, ("#333", "#eee", "#ccc"))
    hf_tag = " &nbsp;|&nbsp; HARD FAIL TRIGGERED" if hard_fail else ""
    st.markdown(
        f"""
        <div style="
            background-color: {bg};
            border: 2px solid {border};
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 12px;
        ">
            <div style="color: {fg}; font-size: 28px; font-weight: 800; letter-spacing: 0.5px;">
                {verdict}
            </div>
            <div style="color: {fg}; font-size: 16px; font-weight: 600; margin-top: 4px;">
                Overall Confidence: {score:.1f} / 100{hf_tag}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_register_template_tab() -> None:
    st.subheader("Register Known-Genuine ID Card Template")
    st.info(
        "Upload one known-genuine card, adjust the region boxes on the perspective-corrected preview, "
        "and save to `data/template.json` + `data/template_ref.png`."
    )

    existing_tmpl = load_template()
    base_regions = existing_tmpl.regions if existing_tmpl else default_regions()

    col_cfg, col_prev = st.columns([1, 1.2])

    with col_cfg:
        inst_name = st.text_input(
            "Institution Name",
            value=existing_tmpl.institution_name if existing_tmpl else "Metro Institute of Technology",
        )
        id_regex = st.text_input(
            "ID Number Regex Pattern",
            value=existing_tmpl.id_regex if existing_tmpl else config.DEFAULT_ID_REGEX,
        )
        tmpl_file = st.file_uploader(
            "Upload known-genuine template card (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            key="tmpl_upload",
        )

        st.markdown("#### Mark Card Regions (normalized 0.0 - 1.0)")
        edited_regions: dict[str, RegionBox] = {}
        for r_name in ["logo", "photo", "name", "id_number", "dates", "qr_barcode", "hologram"]:
            box = base_regions.get(r_name, default_regions()[r_name])
            with st.expander(f"Region: {r_name}", expanded=(r_name in ("photo", "id_number"))):
                c1, c2 = st.columns(2)
                rx = c1.slider(f"{r_name} X", 0.0, 0.95, float(box.x), 0.01, key=f"reg_{r_name}_x")
                ry = c2.slider(f"{r_name} Y", 0.0, 0.95, float(box.y), 0.01, key=f"reg_{r_name}_y")
                rw = c1.slider(f"{r_name} Width", 0.04, 0.95, float(box.w), 0.01, key=f"reg_{r_name}_w")
                rh = c2.slider(f"{r_name} Height", 0.04, 0.95, float(box.h), 0.01, key=f"reg_{r_name}_h")
                edited_regions[r_name] = RegionBox(x=rx, y=ry, w=rw, h=rh)

    with col_prev:
        ref_bgr = None
        if tmpl_file is not None:
            raw_bgr = _decode_uploaded_bytes(tmpl_file.getvalue())
            if raw_bgr is not None:
                warped_bgr, geom_res, _ = detect_and_warp_card(raw_bgr)
                ref_bgr = warped_bgr
                st.caption(f"Card detection: {geom_res.reason}")
        elif config.TEMPLATE_REF_PATH.exists():
            ref_bgr = cv2.imread(str(config.TEMPLATE_REF_PATH))
            st.caption("Showing currently saved template reference image (`data/template_ref.png`).")

        if ref_bgr is not None:
            preview = draw_regions_overlay(ref_bgr, edited_regions)
            st.image(_bgr_to_rgb(preview), caption="Template Region Overlay Preview", use_container_width=True)

            if st.button("Save Template (template.json + reference image)", type="primary"):
                new_tmpl = CardTemplate(
                    institution_name=inst_name.strip() or "Campus Institution",
                    id_regex=id_regex.strip() or config.DEFAULT_ID_REGEX,
                    aspect_ratio=config.CR80_ASPECT_RATIO,
                    regions=edited_regions,
                    reference_image_path="data/template_ref.png",
                )
                save_template(new_tmpl, ref_bgr)
                st.success("Template saved to `data/template.json` and `data/template_ref.png`.")
        else:
            st.warning("Upload a known-genuine card image on the left to preview and save the template.")


def _render_screen_tab() -> None:
    template = load_template()
    if template is None:
        st.error(
            "No `data/template.json` found. Switch to the **Register Template** tab to create one, "
            "or run `python scripts/generate_test_cards.py` to generate the default template and demo cards."
        )
        return

    with st.sidebar:
        st.header("Screening Controls")
        input_mode = st.radio(
            "Input Source",
            ["Upload Image", "Use Webcam", "Demo Test Cards"],
            index=0,
        )

        use_registry = st.checkbox("Verify against Student Registry CSV", value=True)
        custom_reg_file = None
        if use_registry:
            custom_reg_file = st.file_uploader(
                "Optional custom registry CSV",
                type=["csv"],
                help="Uses data/registry.csv if omitted.",
            )

        second_angle_file = st.file_uploader(
            "Optional 2nd tilted photo (hologram check)",
            type=["jpg", "jpeg", "png"],
            help="Single static photos cannot verify diffractive holograms.",
        )

        st.markdown("---")
        st.caption(f"Active Template: **{template.institution_name}**")
        st.caption(f"ID Regex: `{template.id_regex}`")
        st.caption("Weights: " + ", ".join(f"{k}={v}" for k, v in config.SCORE_WEIGHTS.items()))

    image_bgr: Optional[np.ndarray] = None
    source_label = ""

    if input_mode == "Upload Image":
        up = st.file_uploader("Upload ID card photo or scan (JPG / PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            image_bgr = _decode_uploaded_bytes(up.getvalue())
            source_label = up.name
    elif input_mode == "Use Webcam":
        cam = st.camera_input("Capture ID card using webcam")
        if cam is not None:
            image_bgr = _decode_uploaded_bytes(cam.getvalue())
            source_label = "webcam_capture.png"
    else:
        test_files = sorted(config.TEST_CARDS_DIR.glob("*.png")) if config.TEST_CARDS_DIR.exists() else []
        if not test_files:
            st.warning("No synthetic test cards found in `data/test_cards/`. Run `python scripts/generate_test_cards.py`.")
        else:
            selected_name = st.selectbox(
                "Select a synthetic demo card",
                [p.name for p in test_files],
            )
            chosen = config.TEST_CARDS_DIR / selected_name
            image_bgr = cv2.imread(str(chosen))
            source_label = selected_name

    if image_bgr is None:
        st.info("Select or upload an ID card image above to begin screening.")
        return

    second_angle_bgr = None
    if second_angle_file is not None:
        second_angle_bgr = _decode_uploaded_bytes(second_angle_file.getvalue())

    registry_df = None
    if use_registry:
        if custom_reg_file is not None:
            registry_df = pd.read_csv(custom_reg_file, dtype=str).fillna("")
            registry_df.columns = [c.strip().lower() for c in registry_df.columns]
        else:
            registry_df = load_registry()

    with st.spinner(f"Running 8-point CV & forensic screening on {source_label}..."):
        output = run_verification_pipeline(
            image_bgr=image_bgr,
            template=template,
            registry_df=registry_df,
            second_angle_bgr=second_angle_bgr,
        )

    report = output.report
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown("#### Card Inspection & Forensic Heatmaps")
        st.image(
            _bgr_to_rgb(output.overlay_card_bgr),
            caption="Perspective-corrected card with detected template regions",
            use_container_width=True,
        )

        hm_col1, hm_col2 = st.columns(2)
        with hm_col1:
            st.image(
                _bgr_to_rgb(output.ela_heatmap_bgr),
                caption="ELA Heatmap (bright red/yellow = compression anomaly)",
                use_container_width=True,
            )
        with hm_col2:
            st.image(
                _bgr_to_rgb(output.copymove_vis_bgr),
                caption="Copy-Move Map (clusters & displacement vectors)",
                use_container_width=True,
            )

    with right_col:
        _render_verdict_badge(report.verdict, report.overall_score, report.hard_fail_triggered)

        st.markdown("#### Top Reasons")
        for r in report.top_reasons:
            st.markdown(f"- {r}")

        # Quick OCR vs QR summary
        st.markdown("#### OCR vs QR Payload")
        qr_payload = report.qr_data.get("payload") or {}
        comp_df = pd.DataFrame(
            [
                {
                    "Field": "Name",
                    "Printed (OCR)": report.ocr_data.get("name", "") or "—",
                    "QR Payload": qr_payload.get("name", "") or "—",
                },
                {
                    "Field": "ID Number",
                    "Printed (OCR)": report.ocr_data.get("id_number", "") or "—",
                    "QR Payload": qr_payload.get("id_number", "") or "—",
                },
                {
                    "Field": "Expiry Date",
                    "Printed (OCR)": report.ocr_data.get("expiry_date", "") or report.ocr_data.get("expiry_raw", "") or "—",
                    "QR Payload": qr_payload.get("expiry", "") or "—",
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown("#### Check Breakdown")
        checks_rows = []
        for c in report.checks:
            status_disp = f"{c.status} (HARD FAIL)" if c.hard_fail else c.status
            checks_rows.append(
                {
                    "Check": c.name,
                    "Score": f"{c.score:.0f}/100",
                    "Status": status_disp,
                    "Reason": c.reason,
                }
            )
        st.dataframe(pd.DataFrame(checks_rows), use_container_width=True, hide_index=True)

        # Download report buttons
        dl1, dl2 = st.columns(2)
        json_bytes = build_json_report(report).encode("utf-8")
        pdf_bytes = build_pdf_report(report)
        stem = Path(source_label).stem or "id_screening"
        dl1.download_button(
            label="Download Report (JSON)",
            data=json_bytes,
            file_name=f"{stem}_report.json",
            mime="application/json",
            use_container_width=True,
        )
        dl2.download_button(
            label="Download Report (PDF)",
            data=pdf_bytes,
            file_name=f"{stem}_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


def main() -> None:
    st.title("Campus ID Card Tamper & Forgery Screener")
    st.warning(f"**Disclaimer:** {config.DISCLAIMER_TEXT}")

    tab_screen, tab_register = st.tabs(["Screen ID Card", "Register Template"])
    with tab_screen:
        _render_screen_tab()
    with tab_register:
        _render_register_template_tab()


if __name__ == "__main__":
    main()
