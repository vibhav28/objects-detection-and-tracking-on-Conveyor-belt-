"""Build the demo video from the system's own annotated output (conveyor.run --save-video) plus title cards.

    .venv/bin/python tools/make_demo.py --spec config/demo.yaml --out reports/demo.mp4

The spec lists segments in order. A segment is either a card (title + lines) or a clip (an annotated
video, a time window, and captions that can change partway through). Still images (dashboard
screenshots) are clips too: `image:` instead of `video:`. Everything is scaled to 1280x720 and
encoded with ffmpeg (H.264, no audio).
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 1280, 720, 30
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"     # macOS; falls back to PIL's default elsewhere
YELLOW, WHITE, GREY = (255, 196, 0), (238, 240, 242), (155, 164, 173)


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT, size, index=1 if bold else 0)
    except OSError:
        return ImageFont.load_default(size)


def card(title: str, lines: list[str], kicker: str | None = None) -> np.ndarray:
    img = Image.new("RGB", (W, H), (18, 20, 22)); d = ImageDraw.Draw(img)
    y = 170
    if kicker:
        d.rectangle([90, y, 90 + d.textlength(kicker, font(26, True)) + 24, y + 42], fill=YELLOW)
        d.text((102, y + 6), kicker, font=font(26, True), fill=(21, 23, 26)); y += 70
    d.text((90, y), title, font=font(60, True), fill=WHITE); y += 100
    for ln in lines:
        d.text((90, y), ln, font=font(32), fill=GREY if ln.startswith("  ") else WHITE); y += 50
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def caption(frame: np.ndarray, top: str, sub: str | None) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(over)
    h = 104 if sub else 64
    d.rectangle([0, H - h, W, H], fill=(12, 13, 15, 215))
    d.rectangle([0, H - h, 8, H], fill=YELLOW + (255,))
    d.text((28, H - h + 12), top, font=font(32, True), fill=WHITE)
    if sub:
        d.text((28, H - h + 56), sub, font=font(26), fill=(200, 205, 210))
    return cv2.cvtColor(np.asarray(Image.alpha_composite(img, over).convert("RGB")), cv2.COLOR_RGB2BGR)


def fit(frame: np.ndarray, crop=None) -> np.ndarray:
    """Optional crop [x0, y0, x1, y1], then scale into 1280x720 keeping the aspect ratio (dark bars if needed)."""
    if crop:
        x0, y0, x1, y1 = crop; frame = frame[y0:y1, x0:x1]
    h, w = frame.shape[:2]
    if (w, h) == (W, H):
        return frame
    k = min(W / w, H / h)
    small = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    out = np.empty((H, W, 3), np.uint8); out[:] = small[2, 2]          # pad with the image's own corner colour
    y, x = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def clip_frames(seg: dict):
    caps = seg["captions"]                      # [[at_s, top, sub], ...], at_s relative to the segment start
    def cap_at(t):
        cur = caps[0]
        for c in caps:
            if t >= c[0]:
                cur = c
        return cur[1], (cur[2] if len(cur) > 2 else None)
    n = int(round(seg["dur"] * FPS))
    if "image" in seg:
        still = fit(cv2.imread(str(ROOT / seg["image"])), seg.get("crop"))
        for k in range(n):
            yield caption(still.copy(), *cap_at(k / FPS))
        return
    cap = cv2.VideoCapture(str(ROOT / seg["video"]))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(seg.get("start", 0) * src_fps))
    last = None
    for k in range(n):
        ok, f = cap.read()
        if ok:
            last = f
        if last is None:
            break
        yield caption(fit(last), *cap_at(k / FPS))
    cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", default="config/demo.yaml"); ap.add_argument("--out", default="reports/demo.mp4")
    ap.add_argument("--crf", type=int, default=26)
    a = ap.parse_args(argv)
    spec = yaml.safe_load((ROOT / a.spec).read_text())
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen([spec.get("ffmpeg", "/opt/homebrew/bin/ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           str(out)], stdin=subprocess.PIPE)
    total = 0
    for seg in spec["segments"]:
        if seg.get("card"):
            f = card(seg["card"], seg.get("lines", []), seg.get("kicker"))
            frames = (f for _ in range(int(round(seg["dur"] * FPS))))
        else:
            frames = clip_frames(seg)
        for f in frames:
            ff.stdin.write(f.tobytes()); total += 1
    ff.stdin.close(); ff.wait()
    print(f"{out}: {total / FPS:.1f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
