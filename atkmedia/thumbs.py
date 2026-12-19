"""Event thumbnails and snapshots. A thumbnail is one small colour picture
grabbed by an ffmpeg child at an event peak (worker thread), pHash-deduped so
a camera staring at the same empty doorway does not fill the disk with the
same picture, and capped per video (risk 5: Bill's D: is short of space).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import ffbin
from .logging_setup import get_logger
from .sidecar import write_atomic

log = get_logger("thumbs")

THUMB_W, THUMB_H = 192, 108
CAP_PER_VIDEO = 200


def grab(path, t, size=(THUMB_W, THUMB_H), timeout=20.0):
    """One bgr24 picture at position t (exact seek) -> ndarray (h, w, 3) or
    None. ffmpeg is a child, as always."""
    w, h = size
    argv = [ffbin.ffmpeg_path(), "-hide_banner", "-nostdin", "-loglevel",
            "error", "-ss", "%.3f" % max(0.0, t), "-i", str(path), "-an",
            "-sn", "-dn", "-map", "0:v:0", "-frames:v", "1",
            "-vf", "scale=%d:%d:flags=bilinear,format=bgr24" % (w, h),
            "-f", "rawvideo", "pipe:1"]
    c = ffbin.Child(argv, name="thumb", mem_mb=1024)
    try:
        b = ffbin.read_exact(c.stdout, w * h * 3)
    finally:
        c.wait(timeout)
        c.kill()
    if not b or len(b) < w * h * 3:
        return None
    return np.frombuffer(b, np.uint8).reshape(h, w, 3)


def _dct(n):
    k = np.arange(n)
    m = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    return m * np.sqrt(2 / n)


_D = _dct(32)


def phash(img):
    """64-bit perceptual hash (DCT of a 32x32 grey picture, the top-left
    8x8, against its median) -- the same idea as video_triggers.phash."""
    g = np.asarray(img, np.float32)
    if g.ndim == 3:
        g = g.mean(2)
    h, w = g.shape
    ys = np.linspace(0, h - 1, 32).astype(int)
    xs = np.linspace(0, w - 1, 32).astype(int)
    s = g[np.ix_(ys, xs)]
    d = _D @ s @ _D.T
    low = d[:8, :8].flatten()
    med = np.median(low[1:])
    bits = 0
    for i, v in enumerate(low):
        if v > med:
            bits |= 1 << i
    return bits


def hamming(a, b):
    return bin(int(a) ^ int(b)).count("1")


def write_png(path, img_bgr):
    """Minimal PNG writer (stdlib zlib) -- no Pillow needed in the engine."""
    import struct
    import zlib
    img = np.asarray(img_bgr, np.uint8)
    h, w = img.shape[:2]
    rgb = img[:, :, ::-1]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    write_atomic(path, png)
    return hashlib.sha256(png).hexdigest()


class ThumbCache:
    """Thumbnails for one video in its sidecar's .thumbs folder, with an
    index.json mapping time -> file and pHash."""

    def __init__(self, sidecar, cap=CAP_PER_VIDEO):
        self.sc = sidecar
        self.cap = cap
        self.index_file = sidecar.thumbs / "index.json"
        try:
            self.index = json.loads(self.index_file.read_text("utf-8"))
        except (FileNotFoundError, ValueError, OSError):
            self.index = {"thumbs": []}

    def near(self, t, tol=1.0):
        best = None
        for e in self.index["thumbs"]:
            d = abs(e["t"] - t)
            if d <= tol and (best is None or d < abs(best["t"] - t)):
                best = e
        return best

    def ensure(self, t, dedupe_bits=6):
        """-> path of a thumbnail at (about) t, grabbing one when needed.
        Worker thread only."""
        e = self.near(t, 0.5)
        if e is not None and (self.sc.thumbs / e["file"]).is_file():
            return self.sc.thumbs / e["file"]
        if len(self.index["thumbs"]) >= self.cap:
            e = self.near(t, 1e9)
            return (self.sc.thumbs / e["file"]) if e else None
        img = grab(self.sc.video, t)
        if img is None:
            return None
        ph = phash(img)
        for x in self.index["thumbs"]:
            if hamming(ph, x["phash"]) <= dedupe_bits and \
                    abs(x["t"] - t) < 120 and \
                    (self.sc.thumbs / x["file"]).is_file():
                self.index["thumbs"].append(dict(x, t=round(t, 2)))
                self._save()
                return self.sc.thumbs / x["file"]
        name = "t%09.2f.png" % t
        self.sc.thumbs_dir()
        write_png(self.sc.thumbs / name, img)
        self.index["thumbs"].append({"t": round(t, 2), "file": name,
                                     "phash": ph})
        self._save()
        return self.sc.thumbs / name

    def _save(self):
        write_atomic(self.index_file, json.dumps(self.index))


def snapshot(sidecar, img_bgr, pos, wall=None, sha_video=""):
    """Snapshot as shown: PNG + JSON sidecar (file, position, wall-clock,
    SHA-256 of the PNG) into the video's .thumbs folder. -> PNG path."""
    d = sidecar.thumbs_dir()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = "snap_%s_%010.3f.png" % (stamp, pos)
    p = d / name
    sha = write_png(p, img_bgr)
    meta = {"file": sidecar.video.name, "video_sha256": sha_video,
            "position_s": round(float(pos), 3),
            "wall_clock": None if wall is None else time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(wall)),
            "png_sha256": sha, "taken": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_atomic(p.with_suffix(".json"), json.dumps(meta, indent=1))
    log.info("snapshot %s at %.3f s", p, pos)
    return p
