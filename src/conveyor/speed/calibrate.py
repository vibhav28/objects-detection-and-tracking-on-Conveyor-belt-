"""Calibration: image <-> belt-plane mapping from ArUco markers lying flat on a stopped belt.

Belt coordinates (metres): X along the belt in the direction it runs, Y across it, Z up; Z = 0 is the
belt surface. A layout file gives each marker's centre (x, y) and printed side. Every marker lies with
its top edge towards +Y, so its corners in belt coordinates are known.

From the corners (averaged over many frames to beat pixel noise) we fit the plane homography
H (belt X,Y -> image u,v). With the camera's intrinsics K (focal length and principal point, from a
checkerboard calibration or the lens field of view) H also gives the camera's position above the belt,
which the parallax correction for tall cartons needs (conveyor.speed.objects).
"""
from __future__ import annotations
import json
from pathlib import Path

import cv2
import numpy as np

DICT = cv2.aruco.DICT_4X4_50


def intrinsics(size: tuple[int, int], hfov_deg: float | None = None, K: list | None = None) -> np.ndarray:
    if K is not None:
        return np.asarray(K, float)
    W, H = size
    f = (W / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def marker_corners_belt(x: float, y: float, side_m: float) -> np.ndarray:
    """ArUco corner order (top-left, top-right, bottom-right, bottom-left), top edge towards +Y."""
    h = side_m / 2
    return np.array([[x - h, y + h], [x + h, y + h], [x + h, y - h], [x - h, y - h]])


def detect(frames, ids_wanted: set[int]) -> dict[int, np.ndarray]:
    """Mean sub-pixel corners (4,2) of each wanted marker over the frames where it is found."""
    prm = cv2.aruco.DetectorParameters(); prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), prm)
    acc: dict[int, list] = {}
    for f in frames:
        corners, ids, _ = det.detectMarkers(f)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel().tolist()):
            if i in ids_wanted:
                acc.setdefault(i, []).append(c[0])
    return {i: np.mean(v, 0) for i, v in acc.items()}


def to_belt(H: np.ndarray, uv) -> np.ndarray:
    """Image points (N,2) -> belt-plane points (N,2), metres."""
    p = cv2.perspectiveTransform(np.asarray(uv, np.float64).reshape(-1, 1, 2), np.linalg.inv(H))
    return p.reshape(-1, 2)


def to_image(H: np.ndarray, xy) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(xy, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def pose_from_homography(H: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R (world->camera) and camera centre C (belt coordinates) from a plane homography."""
    B = np.linalg.inv(K) @ H
    lam = 1 / np.linalg.norm(B[:, 0])
    if lam * B[2, 2] < 0:                 # the belt origin must be in front of the camera
        lam = -lam
    r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = -R
    return R, -R.T @ t


def calibrate(frames, layout: dict, size: tuple[int, int]) -> dict:
    markers = {int(k): v for k, v in layout["markers"].items()}
    found = detect(frames, set(markers))
    if len(found) < 1:
        raise RuntimeError("no calibration marker found")
    world, img = [], []
    for i, c in sorted(found.items()):
        m = markers[i]
        world.append(marker_corners_belt(m["x"], m["y"], m["side_mm"] / 1000)); img.append(c)
    world, img = np.concatenate(world), np.concatenate(img)
    H, _ = cv2.findHomography(world, img, 0)
    reproj = np.linalg.norm(to_image(H, world) - img, axis=1)
    cam = layout.get("camera", {})
    K = intrinsics(size, cam.get("hfov_deg"), cam.get("K"))
    R, C = pose_from_homography(H, K)
    sides = {}
    for i, c in found.items():
        w = to_belt(H, c)
        sides[i] = float(np.mean([np.linalg.norm(w[k] - w[(k + 1) % 4]) for k in range(4)]) * 1000)
    return {
        "H_belt_to_image": H.tolist(), "K": K.tolist(), "R_world_to_cam": R.tolist(),
        "camera_centre_m": C.tolist(), "camera_height_m": float(C[2]), "camera_foot_xy_m": C[:2].tolist(),
        "markers_used": sorted(found), "reprojection_rms_px": float(np.sqrt(np.mean(reproj ** 2))),
        "measured_marker_side_mm": sides, "belt": layout.get("belt", {}), "image_size": list(size),
    }


def load(path: Path) -> dict:
    c = json.loads(Path(path).read_text())
    c["H"] = np.array(c["H_belt_to_image"]); c["K"] = np.array(c["K"])
    return c
