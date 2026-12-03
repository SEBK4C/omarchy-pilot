"""
The frame cache must never let a secret through that a full OCR pass would have caught.

Judge: frames are drawn here, so the ground truth (which rows hold a secret) is known.
After every random edit the incremental verdict is checked against that ground truth,
not against the cache's own opinion.
"""
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from omarchy_pilot.local_redact import LocalPreUploadRedactor, _default_scan

W, H = 1600, 1000
LINE_H = 40
ROWS = list(range(40, H - 40, LINE_H))

PLAIN = [
    "File  Edit  View  Window  Help",
    "The quick brown fox jumps over the lazy dog",
    "Hyprland is a dynamic tiling Wayland compositor",
    "def render(frame): return frame.resize((1280, 720))",
    "Total 1,284 items in 37 folders, 2.4 GB free",
    "Wednesday 2 December, 22:41",
    "git commit -m 'tidy the layout solver'",
    "Search results for wayland virtual pointer",
]
SECRETS = [
    "OPENROUTER_API_KEY=" + "sk" + "-or-v1-SYNTHETICDEMOFAKE9876543210",
    "DATABASE_PASSWORD=SyntheticDemoFakePass2026!",
    "GITHUB_TOKEN=" + "ghp" + "_SYNTHETICfake0123456789abcdefXYZ",
    "export AWS_SECRET_ACCESS_KEY=SyntheticFakeSecret0123456789",
]


def _font(size=20):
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


FONT = _font()


def render(page: dict[int, tuple[str, bool]]) -> Image.Image:
    img = Image.new("RGB", (W, H), (18, 22, 32))
    d = ImageDraw.Draw(img)
    for y, (text, _secret) in page.items():
        d.text((40, y), text, fill=(205, 214, 235), font=FONT)
    return img


def covered(page, res) -> tuple[list[int], list[int]]:
    """(secret rows left uncovered, plain rows wrongly covered)."""
    missed, extra = [], []
    for y, (_text, secret) in page.items():
        mid = y + 14
        hit = any(b[1] <= mid <= b[3] for b in res.boxes_px)
        if secret and not hit:
            missed.append(y)
        if not secret and hit:
            extra.append(y)
    return missed, extra


class Counting:
    def __init__(self):
        self.rows = 0
        self.calls = 0

    def __call__(self, gray):
        self.rows += gray.shape[0]
        self.calls += 1
        return _default_scan(gray)


def test_identical_frame_skips_ocr():
    scan = Counting()
    r = LocalPreUploadRedactor(scan_fn=scan)
    page = {ROWS[2]: (PLAIN[1], False), ROWS[5]: (SECRETS[0], True), ROWS[9]: (PLAIN[3], False)}
    img = render(page)
    _, a = r.scrub_before_upload(img, cache_key="w")
    calls = scan.calls
    t0 = time.perf_counter()
    _, b = r.scrub_before_upload(render(page), cache_key="w")
    ms = (time.perf_counter() - t0) * 1000
    assert a.ocr_mode == "full" and b.ocr_mode == "cached", (a.ocr_mode, b.ocr_mode)
    assert scan.calls == calls, "OCR ran on an unchanged frame"
    assert b.prevented and covered(page, b) == ([], []), "cached verdict lost the secret"
    print(f"identical frame: full {a.latency_ms:.0f} ms -> cached {ms:.1f} ms (OCR skipped, secret still masked)")
    assert ms < 60, f"cached path too slow: {ms:.1f} ms"


def test_new_secret_line_is_caught_incrementally():
    scan = Counting()
    r = LocalPreUploadRedactor(scan_fn=scan)
    page = {y: (PLAIN[i % len(PLAIN)], False) for i, y in enumerate(ROWS[::2])}
    _, a = r.scrub_before_upload(render(page), cache_key="w")
    assert not a.prevented
    page[ROWS[11]] = (SECRETS[1], True)        # one new line appears between existing ones
    scan.rows = 0
    _, b = r.scrub_before_upload(render(page), cache_key="w")
    assert b.ocr_mode == "incremental", b.ocr_mode
    assert scan.rows < 0.3 * H, f"re-OCRed {scan.rows} of {H} rows for a one-line change"
    assert covered(page, b) == ([], []), f"incremental pass missed/over-masked: {covered(page, b)}"
    print(f"one new secret line: OCRed {scan.rows}/{H} rows in {b.latency_ms:.0f} ms (full was {a.latency_ms:.0f} ms), caught")


def test_removed_secret_is_released_and_far_secret_is_kept():
    r = LocalPreUploadRedactor()
    page = {ROWS[1]: (SECRETS[0], True), ROWS[10]: (PLAIN[2], False), ROWS[20]: (SECRETS[2], True)}
    _, a = r.scrub_before_upload(render(page), cache_key="w")
    assert covered(page, a) == ([], [])
    page[ROWS[20]] = (PLAIN[4], False)          # bottom secret replaced by plain text
    _, b = r.scrub_before_upload(render(page), cache_key="w")
    assert b.ocr_mode == "incremental"
    assert covered(page, b) == ([], []), covered(page, b)   # top secret (untouched rows) still masked
    assert len(b.boxes_px) == 1


def test_scopes_do_not_share_a_cache_and_big_changes_rescan():
    r = LocalPreUploadRedactor()
    clean = {ROWS[3]: (PLAIN[0], False)}
    leak = {y: (SECRETS[i % 4] if i % 3 == 0 else PLAIN[i % 8], i % 3 == 0) for i, y in enumerate(ROWS)}
    r.scrub_before_upload(render(clean), cache_key="a")
    _, other = r.scrub_before_upload(render(leak), cache_key="b")
    assert other.ocr_mode == "full" and covered(leak, other)[0] == []
    _, big = r.scrub_before_upload(render(leak), cache_key="a")     # scope a: whole frame changed
    assert big.ocr_mode == "full" and covered(leak, big)[0] == []


def test_random_edits_match_ground_truth():
    """The property that matters: after any sequence of edits, every secret on screen is masked."""
    rng = random.Random(20261202)
    r = LocalPreUploadRedactor()
    page = {y: (rng.choice(PLAIN), False) for y in rng.sample(ROWS, 8)}
    modes = {"full": 0, "incremental": 0, "cached": 0}
    for step in range(30):
        op = rng.random()
        if op < 0.45:                                   # a line appears or is replaced
            secret = rng.random() < 0.5
            page[rng.choice(ROWS)] = (rng.choice(SECRETS if secret else PLAIN), secret)
        elif op < 0.7 and page:                         # a line disappears
            page.pop(rng.choice(list(page)))
        elif op < 0.8:                                  # a new page
            page = {y: ((rng.choice(SECRETS), True) if rng.random() < 0.3 else (rng.choice(PLAIN), False))
                    for y in rng.sample(ROWS, 12)}
        # else: nothing changes
        _, res = r.scrub_before_upload(render(page), cache_key="fuzz")
        modes[res.ocr_mode] += 1
        missed, extra = covered(page, res)
        assert not missed, f"step {step} ({res.ocr_mode}): secret at rows {missed} was NOT masked"
        assert not extra, f"step {step} ({res.ocr_mode}): plain rows {extra} masked"
    print("random edits, modes used:", modes)
    assert modes["incremental"] >= 5 and modes["cached"] >= 1


def test_coarse_perceptual_hash_is_blind_to_a_new_secret_line():
    """
    Why this gate does not use a 32x18 perceptual hash, measured rather than asserted.
    On an ordinary two-tone desktop (dark app beside a light page) a new line of text moves
    no cell across the mean. (On a flat single-colour frame the same hash does flip a few
    bits, so it is not always blind; it is just never a guarantee.)
    """
    def ahash(img):
        g = np.asarray(img.convert("L").resize((32, 18), Image.Resampling.BOX), dtype=np.float32)
        return g > g.mean()

    def desktop(extra: str | None):
        img = Image.new("RGB", (W, H), (250, 250, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W // 2, H], fill=(28, 30, 38))                 # dark app on the left
        for i, y in enumerate(ROWS[::2]):
            d.text((40, y), PLAIN[i % len(PLAIN)][:44], fill=(205, 214, 235), font=FONT)
            d.text((W // 2 + 40, y), PLAIN[(i + 3) % len(PLAIN)], fill=(30, 30, 30), font=FONT)
        if extra:
            d.text((W // 2 + 40, ROWS[11]), extra, fill=(30, 30, 30), font=FONT)
        return img

    before, after = desktop(None), desktop(SECRETS[0])
    flipped = int((ahash(before) != ahash(after)).sum())
    r = LocalPreUploadRedactor()
    r.scrub_before_upload(before, cache_key="w")
    _, res = r.scrub_before_upload(after, cache_key="w")
    masked = any(b[1] <= ROWS[11] + 14 <= b[3] for b in res.boxes_px)
    print(f"32x18 average-hash bits flipped by a new secret line: {flipped} of 576; exact row diff -> {res.ocr_mode}, masked: {masked}")
    assert flipped == 0, "the coarse hash saw it on this fixture; revisit the rationale in local_redact.py"
    assert res.ocr_mode == "incremental" and masked


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
    print("ALL FRAME CACHE TESTS PASSED")
