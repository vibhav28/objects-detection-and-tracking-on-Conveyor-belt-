"""Synthetic belt-speed test with real OpenCV calls. Top-down (already rectified) belt strip.
Belt moves +x at V px/frame; cartons slip at SLIP*V. Sensor noise added each frame."""
import cv2, numpy as np, json, sys
rng = np.random.default_rng(0)
W, H, PAD = 640, 200, 2000
V = 16.7            # px/frame  (0.5 m/s, 15 fps, 2 mm/px)
SLIP = 0.8
N = 40

def belt_texture(kind):
    base = np.full((H, W + PAD), 90, np.float32)
    if kind == "textured":   base += cv2.GaussianBlur(rng.normal(0, 40, base.shape).astype(np.float32), (0, 0), 1.5)
    if kind == "faint":      base += cv2.GaussianBlur(rng.normal(0, 6, base.shape).astype(np.float32), (0, 0), 3)
    if kind in ("plain", "plain+tape"): base += cv2.GaussianBlur(rng.normal(0, 1.0, base.shape).astype(np.float32), (0, 0), 8)
    if kind == "plain+tape":
        for x in range(0, W + PAD, 150): base[:, x:x + 12] = 230      # white tape stripe every 30 cm
    return base

def frame(belt, t, objects):
    off = V * t
    M = np.float32([[1, 0, -(PAD - off) ], [0, 1, 0]])      # sub-pixel shift
    img = cv2.warpAffine(belt, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = np.zeros((H, W), np.uint8)
    for (x0, y0, w, h) in objects:
        x = int(round(x0 + SLIP * V * t))
        if x >= W or x + w <= 0: continue
        cv2.rectangle(img, (x, y0), (x + w, y0 + h), 170, -1)
        cv2.rectangle(img, (x + 8, y0 + 10), (x + 40, y0 + 30), 40, -1)   # printed label = strong corners
        cv2.rectangle(mask, (x, y0), (x + w, y0 + h), 255, -1)
    img += rng.normal(0, 2.0, img.shape).astype(np.float32)               # sensor noise
    return np.clip(img, 0, 255).astype(np.uint8), mask

def lk(a, b, mask_a):
    feat_mask = None if mask_a is None else cv2.bitwise_not(cv2.dilate(mask_a, np.ones((15, 15), np.uint8)))
    p0 = cv2.goodFeaturesToTrack(a, 200, 0.01, 7, mask=feat_mask)
    if p0 is None or len(p0) < 8: return None, 0 if p0 is None else len(p0)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, winSize=(21, 21), maxLevel=3)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - pb, axis=2).ravel() < 0.5)
    if good.sum() < 8: return None, int(good.sum())
    return float(np.median((p1 - p0)[good][:, 0, 0])), int(good.sum())

def farneback(a, b, mask_a):
    f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)
    sel = np.ones(a.shape, bool) if mask_a is None else (cv2.dilate(mask_a, np.ones((15, 15), np.uint8)) == 0)
    return float(np.median(f[..., 0][sel]))

def phase(a, b):
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    return float(dx), float(resp)

def texture_score(a, mask_a):
    sel = cv2.dilate(mask_a, np.ones((15, 15), np.uint8)) == 0
    return float(cv2.Laplacian(a, cv2.CV_32F)[sel].var())

rows = []
for kind in ["textured", "faint", "plain", "plain+tape"]:
    belt = belt_texture(kind)
    for with_obj in [False, True]:
        objs = [(-300 + 230 * i, 40, 130, 110) for i in range(8)] if with_obj else []
        res = {"lk_mask": [], "lk_nomask": [], "fb_mask": [], "phase": [], "nfeat": [], "tex": [], "resp": []}
        prev, pm = frame(belt, 0, objs)
        for t in range(1, N):
            cur, cm = frame(belt, t, objs)
            m = pm if with_obj else np.zeros_like(pm)
            d, n = lk(prev, cur, m); res["lk_mask"].append(d); res["nfeat"].append(n)
            d2, _ = lk(prev, cur, None); res["lk_nomask"].append(d2)
            res["fb_mask"].append(farneback(prev, cur, m))
            dx, r = phase(prev, cur); res["phase"].append(dx); res["resp"].append(r)
            res["tex"].append(texture_score(prev, m))
            prev, pm = cur, cm
        def err(xs):
            ok = [x for x in xs if x is not None]
            if len(ok) < len(xs) * 0.5: return None, len(ok) / len(xs)
            return round(100 * (np.median(ok) - V) / V, 1), round(len(ok) / len(xs), 2)
        row = {"belt": kind, "objects": with_obj}
        for k in ["lk_mask", "lk_nomask", "fb_mask", "phase"]:
            e, cov = err(res[k]); row[k] = e; row[k + "_cov"] = cov
        row["feat"] = int(np.median(res["nfeat"])); row["tex"] = round(float(np.median(res["tex"])), 1); row["resp"] = round(float(np.median(res["resp"])), 3)
        rows.append(row); print(row, flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
