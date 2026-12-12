"""Printable ArUco sheets for the belt (Phase 1).

Sheet 1: twelve 50 mm markers (DICT_4X4_50, ids 0-11) to stick along the belt edge.
Sheet 2: one 150 mm marker (id 20) for calibration / scale, laid flat on the belt.
Each sheet has a 100 mm ruler: measure it after printing; if it isn't 100 mm, printing was scaled
(turn off "fit to page") and the marker size is wrong.

Usage: .venv/bin/python tools/make_markers.py --out print/
"""
import argparse
from pathlib import Path
import cv2, numpy as np
from PIL import Image

DPI = 300
MM = DPI / 25.4                       # pixels per millimetre
A4 = (round(210 * MM), round(297 * MM))
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

def px(mm): return int(round(mm * MM))

def label(img, text, x, y, size=1.0):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size * 2, 0, max(2, int(3 * size)), cv2.LINE_AA)

def ruler(img, x, y):
    L = px(100); cv2.line(img, (x, y), (x + L, y), 0, 4)
    for mm in range(0, 101, 10):
        t = px(6) if mm % 50 == 0 else px(3); cv2.line(img, (x + px(mm), y - t), (x + px(mm), y), 0, 3)
    label(img, "this line must measure exactly 100 mm", x, y + px(9), 0.7)

def marker(img, mid, side_mm, x, y):
    side = px(side_mm); m = cv2.aruco.generateImageMarker(DICT, mid, side)
    img[y:y + side, x:x + side] = m
    # Cut guides are short corner ticks well away from the marker. A full rectangle near the marker
    # gets detected as the marker outline and inflates the measured size (found while testing: 58 mm read for 50 mm).
    q, t = px(8), px(3)
    for cx, cy, sx, sy in [(x - q, y - q, 1, 1), (x + side + q, y - q, -1, 1), (x - q, y + side + q, 1, -1), (x + side + q, y + side + q, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + sx * t, cy), 0, 2); cv2.line(img, (cx, cy), (cx, cy + sy * t), 0, 2)
    label(img, f"id {mid}  {side_mm} mm", x, y + side + px(9), 0.7)

def sheet_small():
    img = np.full((A4[1], A4[0]), 255, np.uint8)
    label(img, "Belt-edge markers  DICT_4X4_50  50 mm", px(15), px(18), 1.1)
    for k in range(12):
        r, c = divmod(k, 3); marker(img, k, 50, px(22 + c * 62), px(32 + r * 62))
    ruler(img, px(55), px(285)); return img

def sheet_big():
    img = np.full((A4[1], A4[0]), 255, np.uint8)
    label(img, "Calibration marker  DICT_4X4_50  150 mm", px(15), px(18), 1.1)
    marker(img, 20, 150, px(30), px(40))
    label(img, "Lay flat on the belt surface, in view of the camera.", px(15), px(220), 0.8)
    label(img, "Measure the printed black square; write the real size in clips.csv.", px(15), px(232), 0.8)
    ruler(img, px(55), px(270)); return img

def save(img, path):
    Image.fromarray(img).save(path, resolution=DPI)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="print"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s, b = sheet_small(), sheet_big()
    save(s, out / "aruco_50mm_ids0-11.png"); save(b, out / "aruco_150mm_id20.png")
    Image.fromarray(s).save(out / "aruco_markers_A4.pdf", resolution=DPI, save_all=True, append_images=[Image.fromarray(b)])
    print("wrote", sorted(p.name for p in out.iterdir()))
