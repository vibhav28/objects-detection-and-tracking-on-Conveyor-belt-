"""Render synthetic conveyor videos with exact ground truth (belt speed, object speeds, count).

Every pixel comes from known geometry, so the ground truth is exact by construction:
  - belt material moves by D(t) = integral of the speed profile (sub-pixel, through the warp itself)
  - each carton moves by slip * D(t) and is drawn as a real 3D box (top face at its true height)
  - the count is the number of cartons whose footprint centre crosses X = count_line_x during the clip
What is NOT modelled: real lens distortion, rolling shutter, belt sag, cartons tipping or touching walls.
"""
from __future__ import annotations
import csv, json, random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import Camera, make_camera, speed_at, displacement

ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


# ---------- textures (all periodic along X so the belt can wrap seamlessly) ----------

def periodic_noise(h: int, w: int, scale_px: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth noise in [-1, 1] that tiles exactly in both directions (FFT low-pass)."""
    n = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    g = np.exp(-((fx ** 2 + fy ** 2) * (np.pi * scale_px) ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(n) * g))
    return out / (np.abs(out).max() + 1e-9)


def belt_tile(cfg: dict, ppm: float, rng: np.random.Generator) -> np.ndarray:
    """One period of belt material: rows = across the belt (+Y at row 0), cols = along the belt."""
    period = cfg["marker_spacing_m"] * 12 if cfg.get("edge_markers") else 1.2
    w, h = int(round(period * ppm)), int(round(cfg["width_m"] * ppm))
    if cfg["texture"] == "plain":
        base = np.array(cfg.get("color", [95, 105, 100]), float)
        img = base + 1.5 * periodic_noise(h, w, 40, rng)[..., None]     # nearly featureless
    else:
        base = np.array(cfg.get("color", [165, 105, 35]), float)       # BGR blue modular belt
        img = base + 18 * periodic_noise(h, w, 6, rng)[..., None] + 10 * periodic_noise(h, w, 1.2, rng)[..., None]
        link = max(2, int(round(0.025 * ppm)))                         # module pitch 25 mm
        img[:, ::link] *= 0.72                                         # hinge lines across the belt
        img[::max(2, link // 2), :] *= 0.9                             # slots along the belt
        for _ in range(int(cfg.get("specks_per_m2", 120) * period * cfg["width_m"])):  # dirt = trackable features
            x, y, r = rng.integers(0, w), rng.integers(0, h), int(rng.integers(1, 4))
            col = tuple(float(c) for c in base * rng.uniform(0.25, 0.6))
            for dx in (-w, 0, w):
                cv2.circle(img, (int(x + dx), int(y)), r, col, -1, cv2.LINE_AA)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if cfg.get("edge_markers"):
        side = int(round(cfg["marker_side_mm"] / 1000 * ppm)); quiet = max(2, side // 5)
        y0 = int(round(0.012 * ppm))                                   # 12 mm from the +Y edge
        for i in range(12):
            x0 = int(round((i + 0.5) * cfg["marker_spacing_m"] * ppm))       # half-step: nothing crosses the tile seam
            cv2.rectangle(img, (x0 - quiet, y0 - quiet), (x0 + side + quiet, y0 + side + quiet), (235, 235, 235), -1)
            img[y0:y0 + side, x0:x0 + side] = cv2.cvtColor(cv2.aruco.generateImageMarker(ARUCO, i, side), cv2.COLOR_GRAY2BGR)
    return img


def carton_texture(l: float, w: float, ppm: float, rng: np.random.Generator) -> np.ndarray:
    tw, th = max(8, int(l * ppm)), max(8, int(w * ppm))
    base = np.array([85, 135, 185], float) * rng.uniform(0.85, 1.1, 3)
    img = base + 12 * periodic_noise(th, tw, 4, rng)[..., None]
    tape = max(2, th // 7)                                             # packing tape along the length
    img[th // 2 - tape // 2: th // 2 + tape // 2] = base * 1.15 + 8
    if rng.random() < 0.6:                                             # shipping label with a barcode
        lx, ly = int(tw * rng.uniform(0.1, 0.5)), int(th * rng.uniform(0.05, 0.25))
        lw, lh = tw // 4, th // 4
        img[ly:ly + lh, lx:lx + lw] = 240
        for k in range(lx + 2, lx + lw - 2, 3):
            if rng.random() < 0.6:
                img[ly + lh // 2: ly + lh - 2, k] = 20
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------- scene ----------

@dataclass
class Carton:
    id: int
    s: float            # X of the footprint centre when belt displacement D = 0
    y: float
    l: float; w: float; h: float
    yaw: float
    group: int          # touching group id (cartons in one group touch end-to-end)
    tex: np.ndarray = field(repr=False, default=None)

    def x_at(self, belt_disp: float, slip: float) -> float:
        return self.s + slip * belt_disp

    def corners(self, x: float) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [self.l / 2, self.w / 2]
        xy = local @ np.array([[c, s], [-s, c]]) + [x, self.y]
        return np.vstack([np.column_stack([xy, np.zeros(4)]), np.column_stack([xy, np.full(4, self.h)])])


def plan_cartons(ocfg: dict, belt_w: float, x_view: float, travel: float, rng: random.Random) -> list[Carton]:
    """Lay cartons out on the belt (upstream of the view) far enough to cover the whole clip."""
    out, s, gid = [], ocfg.get("first_x_m", 0.5 * x_view), 0
    while s > -x_view - travel - 1.0:
        n = rng.randint(*ocfg["group_size"]) if rng.random() < ocfg["touching_prob"] else 1
        y = None
        for k in range(n):
            l, w = rng.uniform(*ocfg["length_m"]), rng.uniform(*ocfg["width_m"])
            h = rng.choice(ocfg["heights_m"])
            yaw = 0.0 if n > 1 else np.radians(rng.uniform(-ocfg["yaw_deg"], ocfg["yaw_deg"]))
            if y is None:
                y = rng.uniform(-(belt_w / 2 - 0.19), belt_w / 2 - 0.19)
            ext = (l * abs(np.cos(yaw)) + w * abs(np.sin(yaw))) / 2
            if out and k > 0:                                          # touching: zero gap
                prev = out[-1]; s = prev.s - prev.l / 2 - ext
            elif out:
                prev = out[-1]
                pext = (prev.l * abs(np.cos(prev.yaw)) + prev.w * abs(np.sin(prev.yaw))) / 2
                s = prev.s - pext - rng.uniform(*ocfg["spacing_m"]) - ext
            out.append(Carton(id=len(out), s=s, y=float(np.clip(y, -(belt_w - w) / 2, (belt_w - w) / 2)),
                              l=l, w=w, h=h, yaw=float(yaw), group=gid))
        gid += 1
    return out


def count_crossings(cartons: list[Carton], disp: list[float], slip: float, line_x: float, fps: float) -> list[dict]:
    """Cartons whose footprint centre goes from X < line to X >= line during the clip, with the frame."""
    res = []
    for c in cartons:
        if c.x_at(disp[0], slip) >= line_x:
            continue
        for i, d in enumerate(disp):
            if c.x_at(d, slip) >= line_x:
                res.append({"id": c.id, "frame": i, "t": round(i / fps, 4)}); break
    return res


# ---------- rendering ----------

def _line_kernel(length: float, angle: float) -> np.ndarray | None:
    if length < 0.75:
        return None
    k = int(np.ceil(length)) | 1
    ker = np.zeros((k, k), np.float32); c = k // 2
    dx, dy = np.cos(angle) * length / 2, np.sin(angle) * length / 2
    cv2.line(ker, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
    return ker / ker.sum()


class Renderer:
    def __init__(self, cam: Camera, scfg: dict, rng: np.random.Generator):
        self.cam, self.cfg, self.rng = cam, scfg, rng
        W, H = cam.size
        bcfg = scfg["belt"]; self.belt_w = bcfg["width_m"]
        # world region seen by the camera (on Z = 0), clamped
        ground = cam.backproject(np.array([[0, 0], [W, 0], [W, H], [0, H]], float))
        self.xmin, self.xmax = max(ground[:, 0].min() - 0.2, -6), min(ground[:, 0].max() + 0.2, 6)
        self.ymin, self.ymax = max(ground[:, 1].min() - 0.2, -6), min(ground[:, 1].max() + 0.2, 6)
        self.H0 = cam.plane_homography(0.0)
        # Texture resolution = the finest image resolution on the visible belt, so the warp never shrinks the
        # texture (shrinking without a pre-filter aliases: the pattern shimmers and biases optical flow).
        self.ppm = scfg.get("texture_ppm") or self._max_image_ppm()
        self.static = self._static_layer()
        tile = belt_tile(bcfg, self.ppm, rng)
        self.period = tile.shape[1] / self.ppm
        reps = int(np.ceil((self.xmax - self.xmin) / self.period)) + 2
        self.belt_tex = np.tile(tile, (1, reps, 1))
        for m in scfg.get("flat_markers", []):                            # e.g. calibration marker on the belt
            self._draw_flat_marker(m)
        poly = np.array([[self.xmin, -self.belt_w / 2], [self.xmax, -self.belt_w / 2],
                         [self.xmax, self.belt_w / 2], [self.xmin, self.belt_w / 2]])
        self.belt_mask = np.zeros((H, W), np.float32)
        cv2.fillConvexPoly(self.belt_mask, self._to_img(poly).round().astype(np.int32), 1.0, cv2.LINE_AA)
        yy, xx = np.mgrid[0:H, 0:W]
        r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / ((W / 2) ** 2 + (H / 2) ** 2)
        self.vignette = (1 - 0.25 * r2).astype(np.float32)[..., None]
        sig = scfg["light"]["noise_sigma"]
        self.noise_bank = [rng.normal(0, sig, (H, W, 3)).astype(np.float32) for _ in range(6)] if sig > 0 else None
        # image direction of belt travel at the image centre, and px per metre there (for motion blur)
        c = cam.backproject(np.array([[W / 2, H / 2]]))[0]
        a, b = self._to_img(np.array([c, c + [0.01, 0]]))
        self.travel_angle = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        self.px_per_m = float(np.hypot(*(b - a)) / 0.01)

    def _max_image_ppm(self) -> float:
        xs = np.linspace(self.xmin, self.xmax, 41); ys = np.linspace(-self.belt_w / 2, self.belt_w / 2, 5)
        P = np.array([[x, y] for x in xs for y in ys]); W, H = self.cam.size
        uv = self._to_img(P); inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        d = 0.005
        sx = np.linalg.norm(self._to_img(P + [d, 0]) - uv, axis=1) / d
        sy = np.linalg.norm(self._to_img(P + [0, d]) - uv, axis=1) / d
        return float(np.clip(np.maximum(sx, sy)[inside].max(), 150, 2000))

    def _to_img(self, xy: np.ndarray) -> np.ndarray:
        p = np.column_stack([xy, np.ones(len(xy))]) @ self.H0.T
        return p[:, :2] / p[:, 2:3]

    def _canvas_to_world(self, x0: float, y_top: float) -> np.ndarray:
        """Canvas px (u, v) -> world (X, Y): X = x0 + u/ppm, Y = y_top - v/ppm."""
        return np.array([[1 / self.ppm, 0, x0], [0, -1 / self.ppm, y_top], [0, 0, 1]])

    def _static_layer(self) -> np.ndarray:
        W, H = self.cam.size; ppm = min(self.ppm, 4000 / max(self.xmax - self.xmin, self.ymax - self.ymin))
        cw, ch = int((self.xmax - self.xmin) * ppm), int((self.ymax - self.ymin) * ppm)
        floor = np.array([120, 122, 125], float) + 22 * periodic_noise(ch, cw, 30, self.rng)[..., None] \
            + 8 * periodic_noise(ch, cw, 2, self.rng)[..., None]
        for _ in range(25):                                                # static stains / cables (must NOT move)
            x, y = int(self.rng.integers(0, cw)), int(self.rng.integers(0, ch))
            cv2.ellipse(floor, (x, y), (int(self.rng.integers(5, 60)), int(self.rng.integers(3, 20))),
                        float(self.rng.uniform(0, 180)), 0, 360, (70, 72, 75), -1, cv2.LINE_AA)
        bw = self.belt_w / 2; rail = 0.045
        for y0 in (bw, -bw - rail):                                         # steel side rails
            v1, v2 = int((self.ymax - (y0 + rail)) * ppm), int((self.ymax - y0) * ppm)
            floor[v1:v2] = np.array([150, 150, 155]) + 10 * periodic_noise(max(1, v2 - v1), cw, 3, self.rng)[..., None]
        floor = np.clip(floor, 0, 255).astype(np.uint8)
        M = np.array([[1 / ppm, 0, self.xmin], [0, -1 / ppm, self.ymax], [0, 0, 1]])
        return cv2.warpPerspective(floor, self.H0 @ M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(120, 122, 125))

    def _draw_flat_marker(self, m: dict) -> None:
        side = int(round(m["side_mm"] / 1000 * self.ppm)); q = side // 6
        u = int(round((m["x"] - (self.xmin - self.period)) * self.ppm)) - side // 2
        v = int(round((self.belt_w / 2 - m["y"]) * self.ppm)) - side // 2
        cv2.rectangle(self.belt_tex, (u - q, v - q), (u + side + q, v + side + q), (240, 240, 240), -1)
        self.belt_tex[v:v + side, u:u + side] = cv2.cvtColor(cv2.aruco.generateImageMarker(ARUCO, m["id"], side), cv2.COLOR_GRAY2BGR)

    def _belt_layer(self, D: float) -> np.ndarray:
        """Belt material shifted by D metres (exact, sub-pixel): fold the shift into the warp."""
        Dp = D % self.period if self.period > 0 else 0.0
        M = self._canvas_to_world(self.xmin - self.period + Dp, self.belt_w / 2)
        return cv2.warpPerspective(self.belt_tex, self.H0 @ M, self.cam.size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)

    def _draw_carton(self, img, mask, c: Carton, x: float, gain: float):
        P = c.corners(x); uv, depth = self.cam.project(P)
        if (depth <= 0).any():
            return
        W, H = self.cam.size
        if uv[:, 0].max() < -5 or uv[:, 0].min() > W + 5 or uv[:, 1].max() < -5 or uv[:, 1].min() > H + 5:
            return
        light = np.array([-0.4, 0.3, 0.87]); light /= np.linalg.norm(light)
        base = c.tex.reshape(-1, 3).mean(0) * 0.92
        for i in range(4):                                                  # side walls facing the camera
            j = (i + 1) % 4; quad = P[[i, j, j + 4, i + 4]]
            n = np.cross(quad[1] - quad[0], quad[3] - quad[0]); n /= np.linalg.norm(n)
            if n @ (quad.mean(0) - P.mean(0)) < 0:                          # make the normal point outward
                n = -n
            if n @ (self.cam.C - quad.mean(0)) <= 0:
                continue
            col = tuple(float(v) for v in base * (0.5 + 0.35 * max(0.0, n @ light)))
            pts = uv[[i, j, j + 4, i + 4]].round().astype(np.int32)
            cv2.fillConvexPoly(img, pts, col, cv2.LINE_AA); cv2.fillConvexPoly(mask, pts, 1.0, cv2.LINE_AA)
        top = uv[4:8].astype(np.float32)
        x0, y0 = np.floor(top.min(0)).astype(int); x1, y1 = np.ceil(top.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            return
        th, tw = c.tex.shape[:2]
        src = np.float32([[0, th], [tw, th], [tw, 0], [0, 0]])                # corner order matches corners()
        T = cv2.getPerspectiveTransform(src, (top - np.float32([x0, y0])).astype(np.float32))
        roi = cv2.warpPerspective(c.tex, T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillConvexPoly(m, (top - [x0, y0]).round().astype(np.int32), 1.0, cv2.LINE_AA)
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m[..., None]) + roi * m[..., None]
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], m)

    def render(self, D: float, v: float, cartons: list[Carton], slip: float, gain: float, exposure: float) -> np.ndarray:
        W, H = self.cam.size
        dyn = self._belt_layer(D).astype(np.float32)
        mask = self.belt_mask.copy()
        vis = [(c, c.x_at(D, slip)) for c in cartons]
        vis.sort(key=lambda cx: -np.linalg.norm(self.cam.C - [cx[1], cx[0].y, cx[0].h / 2]))   # far first
        for c, x in vis:
            self._draw_carton(dyn, mask, c, x, gain)
        ker = _line_kernel(v * exposure * self.px_per_m, self.travel_angle)
        if ker is not None:                                                 # motion blur on moving content only
            dyn = cv2.filter2D(dyn * mask[..., None], -1, ker)
            mask = cv2.filter2D(mask, -1, ker)
            out = dyn + self.static.astype(np.float32) * (1 - mask[..., None])
        else:
            out = dyn * mask[..., None] + self.static.astype(np.float32) * (1 - mask[..., None])
        out = out * self.vignette * gain
        if self.noise_bank:
            out += self.noise_bank[int(self.rng.integers(len(self.noise_bank)))]
        return np.clip(out, 0, 255).astype(np.uint8)


# ---------- clip generation ----------

def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def generate_clip(clip_id: str, scfg: dict, out_dir: Path, seed: int) -> dict:
    fps, (W, H), dur = scfg["fps"], scfg["size"], scfg["duration_s"]
    n = int(round(dur * fps))
    cc = scfg["camera"]
    cam = make_camera(cc["height_m"], cc["tilt_deg"], cc["tilt_axis"], cc["hfov_deg"], (W, H))
    nrng, prng = np.random.default_rng(seed), random.Random(seed)
    rend = Renderer(cam, scfg, nrng)
    keys, slip = scfg["speed_profile"], scfg["objects"]["slip"]
    times = [i / fps for i in range(n)]
    disp = [displacement(keys, t) for t in times]
    x_view = max(abs(rend.xmin), abs(rend.xmax))
    cartons = [] if scfg["objects"].get("none") else plan_cartons(scfg["objects"], rend.belt_w, x_view, slip * disp[-1], prng)
    for c in cartons:
        c.tex = carton_texture(c.l, c.w, 400, nrng)
    line_x = scfg.get("count_line_x", 0.0)
    crossings = count_crossings(cartons, disp, slip, line_x, fps)

    d = out_dir / clip_id; d.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(d / "video.mp4"), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
    if not vw.isOpened():
        raise RuntimeError("cannot open H.264 writer")
    fr = open(d / "frames.csv", "w", newline=""); fw = csv.writer(fr)
    fw.writerow(["frame", "t", "belt_speed_mps", "belt_speed_interval_mps", "belt_disp_m", "light_gain"])
    orow = open(d / "objects.csv", "w", newline=""); ow = csv.writer(orow)
    ow.writerow(["frame", "t", "id", "x_m", "y_m", "speed_mps", "height_m", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                 "visible_frac", "foot_u", "foot_v", "top_u", "top_v"])
    gains = scfg["light"]["gain"]
    for i, t in enumerate(times):
        v = speed_at(keys, t); g = speed_at(gains, t)
        v_int = (displacement(keys, t + 1 / fps) - disp[i]) * fps
        vw.write(rend.render(disp[i], v, cartons, slip, g, scfg["exposure_s"]))
        fw.writerow([i, f"{t:.4f}", f"{v:.6f}", f"{v_int:.6f}", f"{disp[i]:.6f}", f"{g:.3f}"])
        for c in cartons:
            x = c.x_at(disp[i], slip)
            uv, depth = cam.project(c.corners(x))
            if (depth <= 0).any():
                continue
            x1, y1 = uv.min(0); x2, y2 = uv.max(0)
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            frac = (cx2 - cx1) * (cy2 - cy1) / ((x2 - x1) * (y2 - y1))
            (fu, fv), (tu, tv) = cam.project(np.array([[x, c.y, 0], [x, c.y, c.h]]))[0]
            ow.writerow([i, f"{t:.4f}", c.id, f"{x:.5f}", f"{c.y:.5f}", f"{slip * v:.6f}", c.h,
                         *(f"{q:.1f}" for q in (cx1, cy1, cx2, cy2)), f"{frac:.3f}",
                         *(f"{q:.2f}" for q in (fu, fv, tu, tv))])
    vw.release(); fr.close(); orow.close()

    gt = {
        "clip_id": clip_id, "seed": seed, "fps": fps, "size": [W, H], "n_frames": n,
        "camera": {"K": cam.K.tolist(), "R": cam.R.tolist(), "C": cam.C.tolist(), **cc},
        "H_belt_to_image": cam.plane_homography(0.0).tolist(),
        "belt": {k: v for k, v in scfg["belt"].items()}, "speed_profile": keys, "object_slip": slip,
        "light_gain": gains, "exposure_s": scfg["exposure_s"],
        "count_line_x_m": line_x, "expected_count": len(crossings), "crossings": crossings,
        "cartons": [{"id": c.id, "group": c.group, "l": round(c.l, 4), "w": round(c.w, 4), "h": c.h,
                     "yaw_deg": round(float(np.degrees(c.yaw)), 2), "y": round(c.y, 4), "x_at_t0": round(c.x_at(0, slip), 4)}
                    for c in cartons],
        "mean_belt_speed_mps": round(disp[-1] / times[-1], 5) if n > 1 else 0.0,
        "flat_markers": scfg.get("flat_markers", []),
        "not_modelled": ["lens distortion", "rolling shutter", "belt sag", "cartons tipping or rotating on the belt"],
    }
    (d / "gt.json").write_text(json.dumps(gt, indent=1))
    return gt
