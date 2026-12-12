"""Count each tracked carton once, when its reference point crosses a line in the image.

The line is two image points. `forward` is any image point on the side cartons move towards, so the
counter knows which direction is "across". A track is counted when it has been seen at least
`dead_band_px` BEFORE the line and is later seen at least `dead_band_px` PAST it. Jitter around the line
can't count a carton twice, and a track that was never seen before the line (for example a new ID given
to a carton that has already crossed) is never counted. A carton that loses its ID before the line and
gets a new one is still counted once, because the old ID never reached the far side.

The line is a SEGMENT: points beside it (beyond either end, plus `margin_px`) are ignored, so boxes
stacked off the belt, or on a second belt, can't be counted. Draw the segment across the belt only.
"""
from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np

BEFORE, COUNTED = 1, 2


@dataclass
class CountEvent:
    frame: int
    track_id: int
    point: tuple[float, float]


@dataclass
class LineCounter:
    p1: tuple[float, float]
    p2: tuple[float, float]
    forward: tuple[float, float]
    dead_band_px: float = 10.0
    margin_px: float = 0.0
    state: dict[int, int] = field(default_factory=dict)
    events: list[CountEvent] = field(default_factory=list)

    def __post_init__(self):
        a, b = np.asarray(self.p1, float), np.asarray(self.p2, float)
        d = b - a
        if np.hypot(*d) == 0:
            raise ValueError("count line needs two different points")
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        side = float(n @ (np.asarray(self.forward, float) - a))
        if side == 0:
            raise ValueError("forward point lies on the count line")
        self._a, self._n = a, n * np.sign(side)
        self._d, self._len = d / np.hypot(*d), float(np.hypot(*d))

    def signed_distance(self, xy) -> np.ndarray:
        """Pixels from the line; negative = before it, positive = past it."""
        return (np.asarray(xy, float).reshape(-1, 2) - self._a) @ self._n

    def beside(self, xy) -> np.ndarray:
        """True for points whose foot on the line falls outside the segment (+ margin)."""
        t = (np.asarray(xy, float).reshape(-1, 2) - self._a) @ self._d
        return (t < -self.margin_px) | (t > self._len + self.margin_px)

    def update(self, frame: int, track_ids, points) -> list[CountEvent]:
        """Feed one frame's tracks: ids (N,) and reference points (N,2). Returns new count events."""
        new = []
        ids = np.asarray(track_ids).reshape(-1)
        if len(ids) == 0:
            return new
        dist = self.signed_distance(points); off = self.beside(points)
        for tid, s, o, p in zip(ids.tolist(), dist, off, np.asarray(points, float).reshape(-1, 2)):
            st = self.state.get(tid)
            if st == COUNTED or o:
                continue
            if s <= -self.dead_band_px:
                self.state[tid] = BEFORE
            elif s >= self.dead_band_px and st == BEFORE:
                self.state[tid] = COUNTED
                ev = CountEvent(frame, int(tid), (float(p[0]), float(p[1])))
                new.append(ev); self.events.append(ev)
        return new

    @property
    def count(self) -> int:
        return len(self.events)


def box_points(xyxy: np.ndarray, point: str = "center") -> np.ndarray:
    """Reference point of each box: 'center' or 'bottom' (bottom-centre, for an oblique camera)."""
    b = np.asarray(xyxy, float).reshape(-1, 4)
    cx = (b[:, 0] + b[:, 2]) / 2
    if point == "center":
        return np.stack([cx, (b[:, 1] + b[:, 3]) / 2], 1)
    if point == "bottom":
        return np.stack([cx, b[:, 3]], 1)
    raise ValueError(f"unknown point {point!r}")
