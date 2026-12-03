"""Verify local Indra OCR pre-upload secret redaction catches secrets & has 0 false positives."""
import os
from PIL import Image, ImageDraw, ImageFont
from omarchy_pilot.local_redact import LocalPreUploadRedactor


def _load_mono_font(size: int = 22):
    for fp in (
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _make_synthetic_env_image() -> Image.Image:
    img = Image.new("RGB", (1100, 360), (18, 22, 32))
    draw = ImageDraw.Draw(img)
    font = _load_mono_font(22)
    draw.text((40, 40), "# Synthetic .env fixture (not real keys)", fill=(160, 175, 200), font=font)
    draw.text((40, 100), "OPENROUTER_API_KEY=" + "sk" + "-or-v1-SYNTHETICDEMOFAKE9876543210", fill=(121, 192, 255), font=font)
    draw.text((40, 160), "OPENAI_API_KEY=" + "sk" + "-proj-SYNTHETICFAKEKEY1234567890abcd", fill=(121, 192, 255), font=font)
    draw.text((40, 220), "DATABASE_PASSWORD=SyntheticDemoFakePass2026!", fill=(121, 192, 255), font=font)
    return img


def _make_clean_desktop_image() -> Image.Image:
    clean_path = os.environ.get("OMARCHY_PILOT_CLEAN_PNG", "").strip()
    if clean_path and os.path.isfile(clean_path):
        return Image.open(clean_path).convert("RGB")
    img = Image.new("RGB", (1280, 720), (24, 28, 38))
    draw = ImageDraw.Draw(img)
    font = _load_mono_font(20)
    lines = [
        "Omarchy Linux — Hyprland + Quickshell Workspace",
        "File   Edit   View   Navigate   Help",
        "Wikipedia: Wayland is a communication protocol that specifies",
        "the communication between a display server and its clients.",
        "Total 42 files, 1.8 GB free — Thursday 12:30 UTC",
    ]
    for i, line in enumerate(lines):
        draw.text((48, 60 + i * 70), line, fill=(225, 232, 245), font=font)
    return img


def test_local_pre_redaction():
    redactor = LocalPreUploadRedactor(enabled=True)
    img = _make_synthetic_env_image()

    # Pass 1: should catch all 3 synthetic secret lines locally BEFORE any upload!
    scrubbed, res1 = redactor.scrub_before_upload(img)
    print("Pass 1 (synthetic .env):", res1.to_dict())
    assert res1.prevented is True, f"Expected pre-redaction to trigger, got {res1}"
    assert len(res1.boxes_px) >= 3, f"Expected all 3 secret lines boxed, got {len(res1.boxes_px)}"

    # Pass 2: re-scanning the pre-redacted image should find ZERO readable secrets!
    _, res2 = redactor.scrub_before_upload(scrubbed)
    print("Pass 2 (re-scan scrubbed):", res2.to_dict())
    assert res2.prevented is False, f"Secret still readable after local redaction! {res2}"

    # Pass 3: clean desktop screenshot should have ZERO false positives!
    clean_img = _make_clean_desktop_image()
    _, res3 = redactor.scrub_before_upload(clean_img)
    print("Pass 3 (clean desktop):", res3.to_dict())
    assert res3.prevented is False, f"False positive on clean desktop! {res3}"


if __name__ == "__main__":
    test_local_pre_redaction()
    print("ALL LOCAL PRE-UPLOAD REDACTION TESTS PASSED!")
