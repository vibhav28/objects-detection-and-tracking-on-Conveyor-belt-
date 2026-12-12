"""Belt speed from the belt surface only (Task 4): Lucas-Kanade + phase correlation, confidence-gated.

1. Rectify: warp each frame to a top-down map of the belt (`res_m` metres per pixel), so a pixel is the
   same distance everywhere and belt motion is a pure shift along the map's columns.
2. Mask cartons (and anything else the detector finds) generously: every mask, warped into the map and
   grown by `pad_px` (Lucas-Kanade half-window + the largest per-frame motion).
3. Lucas-Kanade on corners of the exposed belt, forward-backward checked. Trusted only if enough points
   agree: median absolute deviation of their shifts <= `lk_max_mad_px`. Corners are chosen with an
   ABSOLUTE strength threshold, so a plain belt yields few or none instead of its strongest noise.
4. Phase correlation on a strip along each belt edge, used only if the strip is almost carton-free and
   has real texture after band-pass filtering (`pc_min_texture`). Without that check a plain belt gave a
   confident 0: the strip's static shading (vignetting) matched itself. Trusted only if its peak
   response >= `pc_min_response`.
5. Fuse: one trusted method -> its value; both trusted and agreeing -> LK (more precise); both trusted
   but disagreeing -> no reading. Then a rolling median over the last `smooth_s` of accepted readings
   (over the last `hold_s` during a short gap); if nothing was accepted for `hold_s`, the result is
   NO READING (None) -- never 0, never a value older than `hold_s`.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class BeltConfig:
    res_m: float = 0.002
    x_range_m: tuple[float, float] = (-1.0, 1.0)
    edge_margin_m: float = 0.01           # keep this far inside the belt edges
    pad_px: int = 25                      # carton mask growth in map pixels
    lk_win: int = 21
    lk_max_points: int = 300
    lk_min_eig: float = 0.003             # absolute cornerMinEigenVal threshold (image scaled to 0..1)
    lk_min_points: int = 20
    lk_max_mad_px: float = 0.2
    lk_max_fb_px: float = 0.5
    pc_strip_m: float = 0.07
    pc_max_masked: float = 0.02
    pc_min_response: float = 0.3
    pc_min_texture: float = 8.0           # std of the band-passed strip; a plain belt is ~0.3-3.4
    agree_rel: float = 0.05
    agree_abs_mps: float = 0.01
    smooth_s: float = 1.0
    hold_s: float = 2.0
    max_pair_frames: float = 3.5          # frames more than this many frame periods apart aren't compared
                                          # (skipped frames, reconnects): the motion may exceed pad_px


@dataclass
class Raw:
    speed: float | None
    ok: bool
    why: str
    detail: dict = field(default_factory=dict)


class BeltRectifier:
    """Image <-> top-down belt map. Map column c, row r <-> belt X = x0 + c*res, Y = y_top - r*res."""

    def __init__(self, H_belt_to_image: np.ndarray, image_size: tuple[int, int], belt_width_m: float,
                 belt_y_centre_m: float, cfg: BeltConfig):
        self.cfg = cfg
        hw = belt_width_m / 2 - cfg.edge_margin_m
        self.y_top, self.y_bot = belt_y_centre_m + hw, belt_y_centre_m - hw
        self.x0, x1 = cfg.x_range_m
        self.w = int(round((x1 - self.x0) / cfg.res_m)); self.h = int(round((self.y_top - self.y_bot) / cfg.res_m))
        S = np.array([[cfg.res_m, 0, self.x0], [0, -cfg.res_m, self.y_top], [0, 0, 1]])
        self.M = np.asarray(H_belt_to_image, float) @ S          # map pixel -> image pixel
        W, Hh = image_size
        self.valid = self.warp(np.full((Hh, W), 255, np.uint8), cv2.INTER_NEAREST) == 255
        self.valid = cv2.erode(self.valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    def warp(self, img: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
        return cv2.warpPerspective(img, self.M, (self.w, self.h), flags=interp | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def object_mask(self, polys: list[np.ndarray], image_size: tuple[int, int]) -> np.ndarray:
        W, Hh = image_size
        m = np.zeros((Hh, W), np.uint8)
        for p in polys:
            if p is not None and len(p) >= 3:
                cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255)
        mw = self.warp(m, cv2.INTER_NEAREST)
        k = 2 * self.cfg.pad_px + 1
        return cv2.dilate(mw, np.ones((k, k), np.uint8)) > 0


def lk_shift(a: np.ndarray, b: np.ndarray, usable: np.ndarray, cfg: BeltConfig) -> Raw:
    """Median column shift (map px) of belt corners from map a to map b."""
    af = a.astype(np.float32) / 255
    eig = cv2.cornerMinEigenVal(af, 7)
    cand = (eig >= cfg.lk_min_eig) & usable
    if cand.sum() < cfg.lk_min_points:
        return Raw(None, False, "lk: too few belt corners", {"corners": int(cand.sum())})
    p0 = cv2.goodFeaturesToTrack(a, cfg.lk_max_points, 1e-6, 7, mask=cand.astype(np.uint8) * 255)
    if p0 is None or len(p0) < cfg.lk_min_points:
        return Raw(None, False, "lk: too few belt corners", {"corners": 0 if p0 is None else len(p0)})
    kw = dict(winSize=(cfg.lk_win, cfg.lk_win), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **kw)
    p2, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **kw)
    fb = np.linalg.norm((p2 - p0).reshape(-1, 2), axis=1)
    good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb <= cfg.lk_max_fb_px)
    if good.sum() < cfg.lk_min_points:
        return Raw(None, False, "lk: too few points pass forward-backward", {"points": int(good.sum())})
    d = (p1 - p0).reshape(-1, 2)[good]
    dx = d[:, 0]; med = float(np.median(dx)); mad = float(np.median(np.abs(dx - med)))
    dy = float(np.median(d[:, 1]))
    det = {"points": int(good.sum()), "mad_px": mad, "dx_px": med, "dy_px": dy}
    if mad > cfg.lk_max_mad_px:
        return Raw(None, False, "lk: points disagree", det)
    return Raw(med, True, "ok", det)


def band_pass(x: np.ndarray) -> np.ndarray:
    """Difference of Gaussians: removes smooth static shading (vignetting, light falloff) that would
    otherwise give phase correlation a confident zero shift on a belt with no texture of its own."""
    x = x.astype(np.float32)
    return cv2.GaussianBlur(x, (0, 0), 1.0) - cv2.GaussianBlur(x, (0, 0), 4.0)


def phase_shift(a: np.ndarray, b: np.ndarray, blocked: np.ndarray, valid: np.ndarray, cfg: BeltConfig) -> Raw:
    """Column shift from phase correlation on the cleanest edge strip."""
    n = max(8, int(round(cfg.pc_strip_m / cfg.res_m)))
    best = Raw(None, False, "phase: no clean strip")
    for rows in (slice(0, n), slice(a.shape[0] - n, a.shape[0])):
        cols = np.flatnonzero(valid[rows].all(0))
        if len(cols) < 4 * n:
            continue
        c = slice(cols[0], cols[-1] + 1)
        if blocked[rows, c].mean() > cfg.pc_max_masked:
            continue
        sa, sb = band_pass(a[rows, c]), band_pass(b[rows, c])
        tex = float(min(sa.std(), sb.std()))
        if tex < cfg.pc_min_texture:
            if "response" not in best.detail:
                best = Raw(None, False, "phase: strip has no texture", {"texture": tex})
            continue
        win = cv2.createHanningWindow((sa.shape[1], sa.shape[0]), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(sa, sb, win)
        if best.detail.get("response", -1) < resp:
            ok = resp >= cfg.pc_min_response and abs(dy) < 1.0
            best = Raw(dx if ok else None, ok, "ok" if ok else "phase: weak peak",
                       {"response": float(resp), "dx_px": float(dx), "dy_px": float(dy), "texture": tex})
    return best


class BeltSpeed:
    def __init__(self, rect: BeltRectifier, fps: float, cfg: BeltConfig):
        self.rect, self.fps, self.cfg = rect, fps, cfg
        self.prev = None; self.prev_block = None; self.prev_t = None
        self.accepted: deque = deque()            # (t, speed)
        self.last_ok_t = None

    def step(self, frame_idx: int, frame_bgr: np.ndarray, polys: list[np.ndarray], t: float | None = None) -> dict:
        """Feed one frame and its detector masks. Returns the raw pair reading and the smoothed value.
        t: the frame's time in seconds, for streams that skip frames; without it, frame_idx / fps.
        A pixel shift is turned into m/s with the real time between the two frames."""
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        m = self.rect.warp(g)
        block = self.rect.object_mask(polys, (g.shape[1], g.shape[0])) | ~self.rect.valid
        t = frame_idx / self.fps if t is None else t
        out = {"frame": frame_idx, "raw": None, "raw_status": "first frame", "lk": None, "phase": None}
        dt = None if self.prev is None else t - self.prev_t
        if dt is not None and not (0 < dt <= self.cfg.max_pair_frames / self.fps):
            out["raw_status"] = f"no reading: {dt:.3f} s since the last frame"
        elif self.prev is not None:
            blocked = block | self.prev_block
            usable = ~blocked
            lk = lk_shift(self.prev, m, usable, self.cfg)
            pc = phase_shift(self.prev, m, blocked, self.rect.valid, self.cfg)
            k = self.cfg.res_m / dt
            vl = lk.speed * k if lk.ok else None
            vp = pc.speed * k if pc.ok else None
            out.update(lk=vl, phase=vp, lk_why=lk.why, phase_why=pc.why, lk_detail=lk.detail, phase_detail=pc.detail)
            if vl is not None and vp is not None:
                if abs(vl - vp) <= max(self.cfg.agree_abs_mps, self.cfg.agree_rel * max(abs(vl), abs(vp))):
                    out.update(raw=vl, raw_status="ok: lk + phase agree")
                else:
                    out.update(raw=None, raw_status="no reading: lk and phase disagree")
            elif vl is not None:
                out.update(raw=vl, raw_status="ok: lk only")
            elif vp is not None:
                out.update(raw=vp, raw_status="ok: phase only")
            else:
                out.update(raw=None, raw_status=f"no reading: {lk.why}; {pc.why}")
            if out["raw"] is not None:
                self.accepted.append((t, out["raw"])); self.last_ok_t = t
        while self.accepted and self.accepted[0][0] < t - self.cfg.hold_s:
            self.accepted.popleft()
        recent = [(tt, v) for tt, v in self.accepted if tt >= t - self.cfg.smooth_s]
        if recent:
            out.update(speed=float(np.median([v for _, v in recent])), status="ok", used_t=[tt for tt, _ in recent])
        elif self.accepted:                    # gap shorter than hold_s: the accepted readings still held
            out.update(speed=float(np.median([v for _, v in self.accepted])), status="ok (holding)",
                       used_t=[tt for tt, _ in self.accepted])
        else:
            out.update(speed=None, status="NO READING", used_t=[])
        self.prev, self.prev_block, self.prev_t = m, block, t
        return out
