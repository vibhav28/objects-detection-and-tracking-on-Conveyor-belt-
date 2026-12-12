"""Exact geometry for synthetic belt videos: pinhole camera, plane homographies, speed profiles.

World frame (metres): X along the belt in the direction of travel, Y across the belt, Z up.
The belt surface is the plane Z = 0. Image axes: u right, v down. Camera axes: x right, y down, z forward.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Camera:
    K: np.ndarray        # 3x3 intrinsics
    R: np.ndarray        # 3x3 world -> camera rotation (rows = camera axes in world coords)
    C: np.ndarray        # camera centre in world coords (3,)
    size: tuple[int, int]  # (width, height) in px

    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixel coords (N,2) and depth along the optical axis (N,)."""
        Pc = (np.asarray(P, float) - self.C) @ self.R.T
        uv = Pc @ self.K.T
        return uv[:, :2] / uv[:, 2:3], Pc[:, 2]

    def plane_homography(self, z: float = 0.0) -> np.ndarray:
        """3x3 H mapping (X, Y, 1) on the plane Z = z to image pixels."""
        r1, r2, r3 = self.R[:, 0], self.R[:, 1], self.R[:, 2]
        t = -self.R @ self.C + r3 * z
        H = self.K @ np.column_stack([r1, r2, t])
        return H / H[2, 2]

    def backproject(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Pixels (N,2) -> world (N,2) on the plane Z = z."""
        Hinv = np.linalg.inv(self.plane_homography(z))
        p = np.column_stack([uv, np.ones(len(uv))]) @ Hinv.T
        return p[:, :2] / p[:, 2:3]


def make_camera(height_m: float, tilt_deg: float, tilt_axis: str, hfov_deg: float, size: tuple[int, int]) -> Camera:
    """Camera looking at the world origin. tilt 0 = straight down; 'along' = camera moved upstream
    (perspective along the travel direction), 'across' = moved to the side of the belt."""
    w, h = size
    f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    off = height_m * np.tan(np.radians(tilt_deg))
    C = np.array([-off, 0.0, height_m]) if tilt_axis == "along" else np.array([0.0, -off, height_m])
    z = -C / np.linalg.norm(C)                         # forward: towards the origin
    x = np.array([1.0, 0, 0]) - z[0] * z               # image right = belt travel direction (Gram-Schmidt)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Camera(K=K, R=np.vstack([x, y, z]), C=C, size=(w, h))


# ---------- speed profiles: keyframes [(t_s, v_mps), ...], linear between, constant outside ----------

def speed_at(keys: list, t: float) -> float:
    ts = [k[0] for k in keys]; vs = [k[1] for k in keys]
    return float(np.interp(t, ts, vs))


def displacement(keys: list, t: float) -> float:
    """Exact integral of the piecewise-linear speed profile from 0 to t (metres)."""
    ts = [0.0] + [k[0] for k in keys if 0 < k[0] < t] + [t]
    ts = sorted(set(ts))
    vs = [speed_at(keys, x) for x in ts]
    return float(sum((b - a) * (va + vb) / 2 for a, b, va, vb in zip(ts, ts[1:], vs, vs[1:])))
