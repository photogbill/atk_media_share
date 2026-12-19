"""Fisheye dewarp for the Media player (copied from atkwatch/streams/dewarp.py,
not imported -- the atk_share precedent). VIEW ONLY: the file is never
changed; the picture is remapped in the player's reader thread.

Original note (atkwatch, Bill, 2026-11-26: "I kept thinking about 14"):

Camera.dewarp chooses how a fisheye camera's round picture is shown:
  ""          off -- the round picture as the camera sends it
  "panorama"  CEILING mount, looking down: the whole 360 deg ring unrolled
              into one wide strip (horizon at the top, the floor under the
              camera at the bottom)
  "double"    CEILING mount: the same ring as two 180 deg strips stacked, so
              it fits a normal-shaped window without being tiny
  "wall180"   WALL mount, looking out: the 180 deg view straightened (a
              cylindrical projection -- straight uprights stay straight,
              nothing is cut off left or right)

The lens circle is found from the picture itself (the black border round a
fisheye image) the first time a non-dark frame of each size arrives; a frame
with no border is taken as a circle filling the frame. The lens is assumed
equidistant with a 180 deg field across the circle -- what nearly every
security fisheye is. If the result looks bowed, Mirror and Rotate still apply
(they are done first, on the round picture).

LIVE VIEW ONLY. Recordings keep the round picture (turned / mirrored if set):
the circle is everything the camera saw, a dewarped view throws part of it
away and resamples the rest, and it can be dewarped again later. This is also
how NVRs handle fisheye recordings.

numpy (OpenCV's remap when present: several times faster). Qt-free.
"""
from __future__ import annotations

import math
import threading

MODES = ("", "panorama", "double", "wall180")
LABELS = {"": "Off (round picture)",
          "panorama": "Ceiling — 360° panorama",
          "double": "Ceiling — double panorama (2 × 180°)",
          "wall180": "Wall — 180° straightened"}
INNER = 0.12          # panorama: skip the inner 12 % of the circle (smeared)
MAX_W = 1920          # output width cap (keeps the remap cheap on 4K/12MP)


def mode_of(camera):
    m = str(getattr(camera, "dewarp", "") or "").strip().lower()
    return m if m in MODES else ""


def find_circle(img, thresh=24, min_frac=0.02):
    """(cx, cy, R) of the lens circle in a BGR/gray frame, or None for a
    frame too dark to tell (try again on a later one)."""
    import numpy as np
    g = img if img.ndim == 2 else img.mean(axis=2)
    h, w = g.shape[:2]
    if float(g.mean()) < 8.0:
        return None
    lit = g > thresh
    cols = np.nonzero(lit.sum(axis=0) > min_frac * h)[0]
    rows = np.nonzero(lit.sum(axis=1) > min_frac * w)[0]
    if cols.size < 8 or rows.size < 8:
        return None
    l, r = int(cols[0]), int(cols[-1])
    t, b = int(rows[0]), int(rows[-1])
    cx = (l + r) / 2.0
    cy = (t + b) / 2.0
    R = max(r - l, b - t) / 2.0
    # a circle cut off by the sensor top/bottom: trust the wider span; a
    # frame with no border at all: a circle that fills the frame
    if R < 0.25 * min(w, h):
        return (w / 2.0, h / 2.0, min(w, h) / 2.0)
    return (cx, cy, R)


def _maps(mode, w, h, circle):
    import numpy as np
    cx, cy, R = circle
    if mode in ("panorama", "double"):
        ring_h = R * (1.0 - INNER)
        W = int(min(MAX_W * (2 if mode == "double" else 1),
                    2 * math.pi * R * 0.75))
        H = int(max(16, ring_h * W / (2 * math.pi * R * 0.75)))
        u = (np.arange(W, dtype=np.float32) + 0.5) / W
        v = (np.arange(H, dtype=np.float32) + 0.5) / H
        theta = (2 * np.pi * u)[None, :]
        rad = (R - v * ring_h)[:, None]
        mx = cx + rad * np.cos(theta)
        my = cy + rad * np.sin(theta)
        if mode == "double":                 # halves stacked: 0-180 / 180-360
            half = W // 2
            mx = np.vstack([mx[:, :half], mx[:, half:half * 2]])
            my = np.vstack([my[:, :half], my[:, half:half * 2]])
    elif mode == "wall180":
        W = int(min(MAX_W, 2 * R * 1.4))
        H = int(W * 0.62)
        lon = ((np.arange(W, dtype=np.float32) + 0.5) / W * 2 - 1) \
            * (np.pi / 2 * 0.97)
        tl = math.tan(math.radians(52))
        yy = ((np.arange(H, dtype=np.float32) + 0.5) / H * 2 - 1) * tl
        lat = np.arctan(yy)[:, None]
        lon = lon[None, :]
        x = np.sin(lon) * np.cos(lat)
        y = np.sin(lat) * np.ones_like(lon)
        z = np.cos(lon) * np.cos(lat)
        th = np.arccos(np.clip(z, -1, 1))            # angle off the lens axis
        ph = np.arctan2(y, x)
        rr = R * th / (np.pi / 2)                    # equidistant, 180 deg
        mx = cx + rr * np.cos(ph)
        my = cy + rr * np.sin(ph)
    else:
        return None
    return (np.ascontiguousarray(mx, dtype=np.float32),
            np.ascontiguousarray(my, dtype=np.float32))


class Dewarper:
    """One per camera. Thread-safe: the tile and a detached window may call
    it at once (with different stream sizes)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._circles = {}        # (w, h) -> (cx, cy, R)
        self._maps = {}           # (mode, w, h) -> (mx, my, mx_i, my_i)
        self._guess = {}          # (w, h) -> frames since a provisional guess

    def reset(self):
        with self._lock:
            self._circles.clear()
            self._maps.clear()

    def apply(self, img, mode):
        import numpy as np
        if not mode or img is None or mode not in MODES:
            return img
        h, w = img.shape[:2]
        key = (mode, w, h)
        # a size whose lens circle was only GUESSED (dark first frames): look
        # for the real circle again every 50 frames until it is found
        n = self._guess.get((w, h))
        if n is not None:
            self._guess[(w, h)] = n + 1
            if n and n % 50 == 0:
                found = find_circle(img)
                if found is not None:
                    with self._lock:
                        self._circles[(w, h)] = found
                        self._guess.pop((w, h), None)
                        for k in [k for k in self._maps if k[1:] == (w, h)]:
                            del self._maps[k]
        m = self._maps.get(key)
        if m is None:
            with self._lock:
                m = self._maps.get(key)
                if m is None:
                    circle = self._circles.get((w, h))
                    if circle is None:
                        circle = find_circle(img)
                        if circle is None:       # too dark to find the lens
                            circle = (w / 2.0, h / 2.0, min(w, h) / 2.0)
                            self._guess.setdefault((w, h), 0)
                        self._circles[(w, h)] = circle
                    mm = _maps(mode, w, h, circle)
                    if mm is None:
                        return img
                    mx, my = mm
                    mxi = np.clip(np.rint(mx), 0, w - 1).astype(np.intp)
                    myi = np.clip(np.rint(my), 0, h - 1).astype(np.intp)
                    m = (mx, my, mxi, myi)
                    self._maps[key] = m
        mx, my, mxi, myi = m
        try:
            import cv2
            return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
        except Exception:                                # noqa: BLE001
            return np.ascontiguousarray(img[myi, mxi])
