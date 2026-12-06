"""Generate default template.json, template_ref.png, and 6 synthetic test cards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.models import CardTemplate
from src.template_manager import default_regions, save_template


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf", r"C:\Windows\Fonts\segoeuib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf", r"C:\Windows\Fonts\segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_synthetic_portrait(w: int, h: int, variant: int = 0) -> np.ndarray:
    """Draw a clean synthetic ID portrait with shading, hair, clothing, and studio grain."""
    rng = np.random.default_rng(100 + variant)
    bg_colors = [(218, 228, 240), (235, 224, 212), (210, 232, 222)]
    bg = bg_colors[variant % len(bg_colors)]
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Subtle radial studio gradient
    arr = np.array(img, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt(((xx - w / 2) / (w * 0.6)) ** 2 + ((yy - h * 0.42) / (h * 0.6)) ** 2)
    arr *= np.clip(1.06 - 0.18 * dist[:, :, None], 0.78, 1.05)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    shirt_colors = [(32, 68, 128), (118, 36, 48), (38, 96, 72)]
    skin_tones = [(216, 174, 142), (186, 140, 108), (232, 194, 166)]
    hair_colors = [(32, 26, 24), (58, 40, 28), (22, 22, 28)]

    shirt = shirt_colors[variant % len(shirt_colors)]
    skin = skin_tones[variant % len(skin_tones)]
    hair = hair_colors[variant % len(hair_colors)]

    # Shoulders / blazer
    draw.ellipse([int(w * 0.08), int(h * 0.66), int(w * 0.92), int(h * 1.25)], fill=shirt)
    # Shirt collar
    draw.polygon(
        [(int(w * 0.38), int(h * 0.68)), (int(w * 0.62), int(h * 0.68)), (int(w * 0.50), int(h * 0.86))],
        fill=(242, 244, 248),
    )
    # Neck
    draw.rectangle([int(w * 0.41), int(h * 0.54), int(w * 0.59), int(h * 0.72)], fill=skin)
    # Hair back
    draw.ellipse([int(w * 0.23), int(h * 0.13), int(w * 0.77), int(h * 0.60)], fill=hair)
    # Face
    draw.ellipse([int(w * 0.27), int(h * 0.19), int(w * 0.73), int(h * 0.62)], fill=skin)
    # Hair fringe
    draw.chord([int(w * 0.26), int(h * 0.14), int(w * 0.74), int(h * 0.40)], 185, 355, fill=hair)

    # Eyes, brows, nose, mouth
    ey = int(h * 0.37)
    draw.ellipse([int(w * 0.36), ey, int(w * 0.42), ey + 9], fill=(35, 35, 40))
    draw.ellipse([int(w * 0.58), ey, int(w * 0.64), ey + 9], fill=(35, 35, 40))
    draw.line([int(w * 0.34), ey - 8, int(w * 0.44), ey - 10], fill=hair, width=3)
    draw.line([int(w * 0.56), ey - 10, int(w * 0.66), ey - 8], fill=hair, width=3)
    draw.line([int(w * 0.50), int(h * 0.39), int(w * 0.48), int(h * 0.48), int(w * 0.53), int(h * 0.48)], fill=(165, 120, 95), width=2)
    draw.arc([int(w * 0.41), int(h * 0.49), int(w * 0.59), int(h * 0.56)], 15, 165, fill=(145, 78, 78), width=3)

    # Subtle realistic photographic grain
    out = np.array(img, dtype=np.float32)
    out += rng.normal(0, 2.2, size=out.shape)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _draw_card_base(
    name: str,
    id_number: str,
    issue_date: str,
    expiry_date: str,
    qr_payload: str,
    portrait_variant: int = 0,
    font_size_override: int | None = None,
) -> np.ndarray:
    """Render a crisp 1000x631 CR80 campus ID card in BGR."""
    w, h = config.WARPED_WIDTH, config.WARPED_HEIGHT
    regions = default_regions()

    img = Image.new("RGB", (w, h), (245, 247, 251))
    draw = ImageDraw.Draw(img)

    # Subtle horizontal micro-tint pattern across lower background (avoid text legibility interference)
    for y in range(175, h - 24, 14):
        draw.line([(16, y), (w - 16, y)], fill=(241, 244, 249), width=1)

    # Card border & navy header banner
    draw.rectangle([0, 0, w - 1, int(h * 0.25)], fill=(18, 52, 102))
    draw.rectangle([0, int(h * 0.25), w - 1, int(h * 0.265)], fill=(214, 165, 42))
    draw.rectangle([0, h - 22, w - 1, h - 1], fill=(18, 52, 102))
    draw.rectangle([2, 2, w - 3, h - 3], outline=(180, 192, 210), width=2)

    # Logo crest inside logo box
    lx1, ly1, lx2, ly2 = regions["logo"].to_pixels(w, h)
    cx, cy = (lx1 + lx2) // 2, (ly1 + ly2) // 2
    draw.polygon(
        [(cx - 42, cy - 42), (cx + 42, cy - 42), (cx + 38, cy + 10), (cx, cy + 48), (cx - 38, cy + 10)],
        fill=(214, 165, 42),
        outline=(255, 255, 255),
    )
    f_logo = _load_font(28, bold=True)
    draw.text((cx - 28, cy - 18), "MIT", fill=(18, 52, 102), font=f_logo)

    # Header titles
    f_title = _load_font(31, bold=True)
    f_sub = _load_font(20, bold=False)
    draw.text((205, 34), "METRO INSTITUTE OF TECHNOLOGY", fill=(255, 255, 255), font=f_title)
    draw.text((205, 82), "OFFICIAL CAMPUS STUDENT IDENTITY CARD", fill=(224, 234, 248), font=f_sub)

    # Field labels and values
    f_label = _load_font(16, bold=True)
    f_name = _load_font(32, bold=True)
    f_id = _load_font(font_size_override or 32, bold=True)
    f_date = _load_font(22, bold=True)
    f_footer = _load_font(13, bold=False)

    nx1, ny1, _, _ = regions["name"].to_pixels(w, h)
    draw.text((nx1, ny1 - 14), "STUDENT NAME", fill=(95, 110, 130), font=f_label)
    draw.text((nx1, ny1 + 14), name, fill=(20, 28, 42), font=f_name)

    ix1, iy1, _, _ = regions["id_number"].to_pixels(w, h)
    draw.text((ix1, iy1 - 12), "ID NUMBER", fill=(95, 110, 130), font=f_label)
    draw.text((ix1, iy1 + 14), id_number, fill=(18, 52, 102), font=f_id)

    dx1, dy1, _, _ = regions["dates"].to_pixels(w, h)
    draw.text((dx1, dy1 + 10), f"ISS: {issue_date}", fill=(38, 46, 58), font=f_date)
    draw.text((dx1, dy1 + 52), f"EXP: {expiry_date}", fill=(38, 46, 58), font=f_date)

    draw.text((28, h - 19), "Property of Metro Institute of Technology  |  If found please return to Campus Security", fill=(230, 236, 245), font=f_footer)

    # QR code
    qx1, qy1, qx2, qy2 = regions["qr_barcode"].to_pixels(w, h)
    qr = qrcode.QRCode(border=2, box_size=8)
    qr.add_data(qr_payload)
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    qr_size = min(qx2 - qx1, qy2 - qy1)
    qr_img = qr_img.resize((qr_size, qr_size), Image.Resampling.NEAREST)
    img.paste(qr_img, (qx1 + ((qx2 - qx1) - qr_size) // 2, qy1 + ((qy2 - qy1) - qr_size) // 2))

    # Hologram metallic badge
    hx1, hy1, hx2, hy2 = regions["hologram"].to_pixels(w, h)
    holo_arr = np.zeros((hy2 - hy1, hx2 - hx1, 3), dtype=np.uint8)
    hh, hw = holo_arr.shape[:2]
    for y in range(hh):
        for x in range(hw):
            hue = int((x * 1.4 + y * 1.8) % 180)
            holo_arr[y, x] = (hue, 150, 220)
    holo_rgb = cv2.cvtColor(holo_arr, cv2.COLOR_HSV2RGB)
    holo_pil = Image.fromarray(holo_rgb)
    hdraw = ImageDraw.Draw(holo_pil)
    hdraw.ellipse([8, 8, hw - 8, hh - 8], outline=(255, 255, 255), width=2)
    hdraw.text((hw // 2 - 26, hh // 2 - 10), "VALID", fill=(255, 255, 255), font=_load_font(18, bold=True))
    img.paste(holo_pil, (hx1, hy1))

    card_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # Paste synthetic portrait cleanly into photo box
    px1, py1, px2, py2 = regions["photo"].to_pixels(w, h)
    portrait = _draw_synthetic_portrait(px2 - px1, py2 - py1, variant=portrait_variant)
    card_bgr[py1:py2, px1:px2] = portrait
    cv2.rectangle(card_bgr, (px1, py1), (px2, py2), (140, 154, 175), 2)

    return card_bgr


def _place_on_desk(card_bgr: np.ndarray, tilt_deg: float = 2.0, seed: int = 1) -> np.ndarray:
    """Place the 1000x631 card onto a dark-slate desk background with slight perspective tilt."""
    rng = np.random.default_rng(seed)
    bg_w, bg_h = 1320, 880
    # Subtle textured desk surface
    desk = np.full((bg_h, bg_w, 3), (58, 66, 78), dtype=np.float32)
    desk += rng.normal(0, 3.0, size=desk.shape)
    desk = np.clip(desk, 0, 255).astype(np.uint8)

    ch, cw = card_bgr.shape[:2]
    # Center destination quad with gentle perspective skew
    ox, oy = (bg_w - cw) // 2, (bg_h - ch) // 2
    dx = int(tilt_deg * 6)
    dy = int(tilt_deg * 4)
    src_pts = np.float32([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]])
    dst_pts = np.float32(
        [
            [ox + dx, oy + dy],
            [ox + cw - dx // 2, oy - dy // 2],
            [ox + cw + dx // 2, oy + ch - dy],
            [ox - dx // 2, oy + ch + dy // 2],
        ]
    )

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_card = cv2.warpPerspective(card_bgr, M, (bg_w, bg_h), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.full((ch, cw), 255, dtype=np.uint8), M, (bg_w, bg_h))

    # Drop shadow
    shadow = cv2.GaussianBlur(mask, (31, 31), 10)
    shadow_f = (shadow.astype(np.float32) / 255.0)[:, :, None] * 0.45
    desk_f = desk.astype(np.float32) * (1.0 - shadow_f)

    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    composite = warped_card.astype(np.float32) * alpha + desk_f * (1.0 - alpha)
    return np.clip(composite, 0, 255).astype(np.uint8)


def main() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.TEST_CARDS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Create and save default template reference & template.json
    ref_payload = json.dumps({"id": "CS2021054", "name": "AARAV SHARMA", "exp": "2028-06-30"})
    ref_card = _draw_card_base("AARAV SHARMA", "CS2021054", "2024-08-01", "2028-06-30", ref_payload, portrait_variant=0)
    tmpl = CardTemplate(
        institution_name="Metro Institute of Technology",
        id_regex=config.DEFAULT_ID_REGEX,
        aspect_ratio=config.CR80_ASPECT_RATIO,
        regions=default_regions(),
        reference_image_path="data/template_ref.png",
    )
    save_template(tmpl, ref_card)
    print(f"Saved template -> {config.TEMPLATE_PATH} and {config.TEMPLATE_REF_PATH}")

    # Test card 1: Genuine
    genuine_card = ref_card.copy()
    cv2.imwrite(str(config.TEST_CARDS_DIR / "01_genuine.png"), _place_on_desk(genuine_card, tilt_deg=2.2, seed=1))

    # Test card 2: Photo swap (different compression, sharp paste seam, plus cloned patch on photo)
    swap_card = genuine_card.copy()
    # Compress base card at lower JPEG quality first to mimic photographed base
    _, enc = cv2.imencode(".jpg", swap_card, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
    swap_card = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    px1, py1, px2, py2 = tmpl.regions["photo"].to_pixels(config.WARPED_WIDTH, config.WARPED_HEIGHT)
    alt_portrait = _draw_synthetic_portrait(px2 - px1, py2 - py1, variant=2)
    # Add copy-moved textured facial/collar patch inside alt_portrait to exercise photo copy-move check
    ph, pw = alt_portrait.shape[:2]
    src_patch = alt_portrait[int(ph * 0.28) : int(ph * 0.56), int(pw * 0.25) : int(pw * 0.68)].copy()
    ph_p, pw_p = src_patch.shape[:2]
    alt_portrait[ph - ph_p - 6 : ph - 6, pw - pw_p - 6 : pw - 6] = src_patch
    swap_card[py1:py2, px1:px2] = alt_portrait
    # Sharp artificial paste border
    cv2.rectangle(swap_card, (px1, py1), (px2, py2), (20, 20, 20), 4)
    cv2.imwrite(str(config.TEST_CARDS_DIR / "02_fake_photo_swap.png"), _place_on_desk(swap_card, tilt_deg=1.8, seed=2))

    # Test card 3: Edited ID number (printed ID altered to CS2021045 while QR has CS2021054 + font size jump + ELA spike)
    edited_base = genuine_card.copy()
    _, enc3 = cv2.imencode(".jpg", edited_base, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
    edited_base = cv2.imdecode(enc3, cv2.IMREAD_COLOR)
    ix1, iy1, ix2, iy2 = tmpl.regions["id_number"].to_pixels(config.WARPED_WIDTH, config.WARPED_HEIGHT)
    # Paint over old ID and write mismatched digits at slightly larger scale / offset
    pil_edit = Image.fromarray(cv2.cvtColor(edited_base, cv2.COLOR_BGR2RGB))
    ed_draw = ImageDraw.Draw(pil_edit)
    ed_draw.rectangle([ix1, iy1 + 10, ix2 - 10, iy2], fill=(245, 247, 251))
    ed_draw.text((ix1, iy1 + 14), "CS2021", fill=(18, 52, 102), font=_load_font(32, bold=True))
    ed_draw.text((ix1 + 122, iy1 + 7), "045", fill=(10, 40, 95), font=_load_font(40, bold=True))
    edited_card = cv2.cvtColor(np.array(pil_edit), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(config.TEST_CARDS_DIR / "03_fake_edited_id.png"), _place_on_desk(edited_card, tilt_deg=1.5, seed=3))

    # Test card 4: Photocopy (B&W grayscale, halftone dot screen, soft blur)
    pc_payload = json.dumps({"id": "CS2021088", "name": "PRIYA NAIR", "exp": "2028-06-30"})
    pc_card = _draw_card_base("PRIYA NAIR", "CS2021088", "2024-08-01", "2028-06-30", pc_payload, portrait_variant=1)
    gray_pc = cv2.cvtColor(pc_card, cv2.COLOR_BGR2GRAY)
    gray_pc = cv2.GaussianBlur(gray_pc, (5, 5), 1.3)
    # Add periodic halftone dot pattern (period 6 px)
    yy, xx = np.mgrid[0 : gray_pc.shape[0], 0 : gray_pc.shape[1]]
    halftone = 16.0 * np.sin(2 * np.pi * xx / 6.0) * np.sin(2 * np.pi * yy / 6.0)
    gray_pc = np.clip(gray_pc.astype(np.float32) + halftone, 0, 255).astype(np.uint8)
    pc_bgr = cv2.cvtColor(gray_pc, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(config.TEST_CARDS_DIR / "04_fake_photocopy.png"), _place_on_desk(pc_bgr, tilt_deg=2.5, seed=4))

    # Test card 5: Screen capture (LCD RGB subpixel moire grid + glare + slight downscale/upscale)
    sc_payload = json.dumps({"id": "CS2021102", "name": "ROHAN VERMA", "exp": "2027-12-31"})
    sc_card = _draw_card_base("ROHAN VERMA", "CS2021102", "2024-01-15", "2027-12-31", sc_payload, portrait_variant=2)
    h_sc, w_sc = sc_card.shape[:2]
    # Simulate phone camera capturing lower-res laptop monitor
    sc_small = cv2.resize(sc_card, (w_sc // 3, h_sc // 3), interpolation=cv2.INTER_AREA)
    sc_up = cv2.resize(sc_small, (w_sc, h_sc), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    yy, xx = np.mgrid[0:h_sc, 0:w_sc]
    moire_grid = 22.0 * np.sin(2 * np.pi * (xx * 0.14 + yy * 0.09)) + 16.0 * np.sin(2 * np.pi * (xx * 0.07 - yy * 0.15))
    sc_up[:, :, 0] += moire_grid + 12.0  # slight blue monitor cast
    sc_up[:, :, 1] += moire_grid * 0.8
    sc_up[:, :, 2] += moire_grid * 0.6
    # Add screen glare hotspot
    glare = np.exp(-(((xx - w_sc * 0.62) / 140.0) ** 2 + ((yy - h_sc * 0.40) / 110.0) ** 2))
    sc_up += glare[:, :, None] * 95.0
    sc_bgr = np.clip(sc_up, 0, 255).astype(np.uint8)
    cv2.imwrite(str(config.TEST_CARDS_DIR / "05_fake_screen_capture.png"), _place_on_desk(sc_bgr, tilt_deg=3.0, seed=5))

    # Test card 6: QR mismatch (card prints CS2021054 / AARAV SHARMA, QR encodes CS2021099 / FAKE USER)
    bad_qr_payload = json.dumps({"id": "CS2021099", "name": "FAKE USER", "exp": "2028-06-30"})
    qr_mismatch_card = _draw_card_base("AARAV SHARMA", "CS2021054", "2024-08-01", "2028-06-30", bad_qr_payload, portrait_variant=0)
    cv2.imwrite(str(config.TEST_CARDS_DIR / "06_fake_qr_mismatch.png"), _place_on_desk(qr_mismatch_card, tilt_deg=1.6, seed=6))

    print(f"Generated 6 synthetic test cards in {config.TEST_CARDS_DIR}")


if __name__ == "__main__":
    main()
