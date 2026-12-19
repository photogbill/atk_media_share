"""Movement: the activity index (plan M3).

Per analysis sample (a small grey picture from ffmpeg), on a 32x32 grid:

  * each cell's change from a slow background model, IN UNITS OF THAT
    CELL'S OWN NOISE (a running estimate) -- a noisy night picture at high
    gain does not read as movement;
  * the frame-wide shift is taken out first (the median change): headlights,
    the IR cut filter, a light switched on, exposure hunting move every cell
    together. That shift is the LIGHT score; what is left over, cell by
    cell, is local change;
  * per cell a 2-bit level is stored: 0 quiet, 1 > 3 sigma, 2 > 5 sigma,
    3 > 8 sigma; plus per-sample scalars.

The raw per-cell levels are what is cached (zlib, about one minute per
block). Sensitivity, minimum blob, minimum duration and ignore zones are all
applied at DRAW time (events.py): nothing is re-decoded to move a slider.
"""
from __future__ import annotations

import json
import os
import re
import struct
import time
from dataclasses import dataclass

import numpy as np

from . import cachefile, decodeargs, ffbin
from .logging_setup import get_logger

log = get_logger("activity")

GRID = 32
LEVELS = (3.0, 5.0, 8.0)
#: scalar columns per sample
COLS = ("frac", "raw_frac", "blob", "cx", "cy", "mean", "shift", "step")
C = {n: i for i, n in enumerate(COLS)}
BLOB_WIN = 6                 # "compact" = inside a 6x6-cell window
SIGMA_FLOOR = 1.0            # grey levels: compression flattens noise to 0
BLOCK_SAMPLES = 240          # one minute at Standard
VERSION = 1


def pack_levels(lv):
    """(32,32) uint8 levels 0..3 -> 256 bytes (2 bits per cell)."""
    f = lv.reshape(-1, 4).astype(np.uint8)
    return (f[:, 0] | (f[:, 1] << 2) | (f[:, 2] << 4) | (f[:, 3] << 6)
            ).astype(np.uint8)


def unpack_levels(packed):
    """(n,256) uint8 -> (n,32,32) uint8."""
    p = np.asarray(packed, np.uint8)
    out = np.stack([p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], -1)
    return out.reshape(p.shape[0], GRID, GRID)


def window_max(mask, win=BLOB_WIN):
    """For (n,32,32) bool -> (count, cy, cx): the most changed cells inside
    any win x win window, per sample, and that window's centre (0..1).
    Vectorised (integral images) so draw-time re-scoring is instant."""
    m = np.asarray(mask, np.int32)
    n = m.shape[0]
    ii = np.zeros((n, GRID + 1, GRID + 1), np.int32)
    ii[:, 1:, 1:] = m.cumsum(1).cumsum(2)
    k = win
    s = (ii[:, k:, k:] - ii[:, :-k, k:] - ii[:, k:, :-k] + ii[:, :-k, :-k])
    flat = s.reshape(n, -1)
    idx = flat.argmax(1)
    cnt = flat[np.arange(n), idx]
    w = GRID - k + 1
    cy = ((idx // w) + k / 2.0) / GRID
    cx = ((idx % w) + k / 2.0) / GRID
    return cnt, cy, cx


class Analyzer:
    """Stateful: feed(gray (H,W) uint8, t) -> (levels (32,32), scalars)."""

    def __init__(self, alpha_bg=0.04, beta_noise=0.03):
        self.alpha = float(alpha_bg)
        self.beta = float(beta_noise)
        self.B = None
        self.V = None
        self.prev_mean = None
        self.n = 0

    def cells(self, gray):
        g = np.asarray(gray, np.float32)
        h, w = g.shape
        ch, cw = h // GRID, w // GRID
        g = g[: ch * GRID, : cw * GRID]
        return g.reshape(GRID, ch, GRID, cw).mean((1, 3))

    def feed(self, gray, t=0.0):
        G = self.cells(gray)
        mean = float(G.mean())
        if self.B is None:
            self.B = G.copy()
            self.V = np.full_like(G, 4.0)          # 2 grey levels to start
            self.prev_mean = mean
            self.n = 1
            sc = np.zeros(len(COLS), np.float32)
            sc[C["mean"]] = mean
            return np.zeros((GRID, GRID), np.uint8), sc
        self.n += 1
        raw = G - self.B
        sig = np.sqrt(np.maximum(self.V, SIGMA_FLOOR ** 2))
        raw_frac = float((np.abs(raw) > LEVELS[0] * sig).mean())
        shift = float(np.median(raw))
        d = raw - shift
        z = np.abs(d) / sig
        lv = ((z > LEVELS[0]).astype(np.uint8) + (z > LEVELS[1]) +
              (z > LEVELS[2])).astype(np.uint8)
        changed = lv > 0
        frac = float(changed.mean())
        cnt, cy, cx = window_max(changed[None])
        step = mean - self.prev_mean
        self.prev_mean = mean
        shift_sigma = shift / float(np.median(sig))
        # -- update the models ---------------------------------------------
        # the frame-wide shift is followed at once (a light switched on is
        # the new normal), local change slowly, and the noise estimate only
        # from cells that look quiet (so movement does not inflate it)
        self.B += shift
        a = np.where(changed, self.alpha * 0.25, self.alpha)
        self.B += a * d
        quiet = z < LEVELS[0]
        d2 = np.minimum(d * d, (4.0 * sig) ** 2)
        warm = 1.0 if self.n < 12 else self.beta   # learn fast at first
        b = np.where(quiet, warm if self.n < 12 else self.beta,
                     self.beta * 0.1)
        self.V += b * (d2 - self.V)
        if self.n < 3:                       # nothing is known yet
            lv[:] = 0
            frac = 0.0
            cnt = np.array([0])
        sc = np.array([frac, raw_frac, float(cnt[0]), float(cx[0]),
                       float(cy[0]), mean, shift_sigma, step], np.float32)
        return lv, sc


# ---------------------------------------------------------------------------
# the cache
# ---------------------------------------------------------------------------
def _block_bytes(ts, scs, lvs):
    n = len(ts)
    return (struct.pack("<i", n) + np.asarray(ts, np.float64).tobytes() +
            np.asarray(scs, np.float32).tobytes() +
            np.asarray(lvs, np.uint8).tobytes())


def _parse_block(b):
    n = struct.unpack_from("<i", b, 0)[0]
    o = 4
    t = np.frombuffer(b, np.float64, n, o)
    o += 8 * n
    sc = np.frombuffer(b, np.float32, n * len(COLS), o).reshape(n, len(COLS))
    o += 4 * n * len(COLS)
    lv = np.frombuffer(b, np.uint8, n * 256, o).reshape(n, 256)
    return t, sc, lv


@dataclass
class Activity:
    """A loaded movement cache."""
    header: dict
    footer: dict
    t: np.ndarray            # (n,) container seconds
    sc: np.ndarray           # (n, len(COLS))
    packed: np.ndarray       # (n, 256)
    complete: bool

    _levels = None

    @property
    def levels(self):
        if self._levels is None:
            self._levels = unpack_levels(self.packed)
        return self._levels

    @property
    def step(self):
        return float(self.header.get("step") or 0.25)

    @property
    def mode(self):
        return str(self.header.get("mode") or "standard")

    def analysed_ranges(self):
        """[(start, end)] of time actually examined (rule 4): the sample
        span minus the timestamp gaps the analyser logged."""
        if len(self.t) == 0:
            return []
        gaps = sorted((self.footer or {}).get("gaps") or
                      self._gaps_from_t())
        out = []
        cur = float(self.t[0])
        for a, b in gaps:
            if a > cur:
                out.append((cur, a))
            cur = max(cur, b)
        end = float(self.t[-1]) + self.step
        if end > cur:
            out.append((cur, end))
        return out

    def _gaps_from_t(self):
        if len(self.t) < 2:
            return []
        dt = np.diff(self.t)
        lim = max(3 * self.step, self.step + 2.0)
        if self.mode == "fast":
            lim = max(lim, 12.0)
        idx = np.nonzero(dt > lim)[0]
        return [(float(self.t[i]) + self.step, float(self.t[i + 1]))
                for i in idx]


def load(path):
    header, blocks, footer = cachefile.read(path)
    ts, scs, lvs = [], [], []
    for b in blocks:
        t, sc, lv = _parse_block(b)
        ts.append(t)
        scs.append(sc)
        lvs.append(lv)
    if ts:
        t = np.concatenate(ts)
        sc = np.concatenate(scs)
        lv = np.concatenate(lvs)
    else:
        t = np.zeros(0)
        sc = np.zeros((0, len(COLS)), np.float32)
        lv = np.zeros((0, 256), np.uint8)
    return Activity(header, footer or {}, t, sc, lv, footer is not None)


# ---------------------------------------------------------------------------
# the run (inside a job process; ffmpeg is a further child)
# ---------------------------------------------------------------------------
_PTS = re.compile(r"pts_time:\s*(-?[\d.]+)")


class AnalysisFailed(RuntimeError):
    pass


def run(path, out_path, *, mode="standard", hw="", info=None, stop=None,
        progress=None, identity=None, priority=0):
    """Analyse `path` into the cache at `out_path` (written to a .part file
    and renamed when complete). Returns the footer dict."""
    from collections import deque
    path = str(path)
    step = decodeargs.MODES.get(mode, 0.25)
    w, h = decodeargs.ANALYSIS_W, decodeargs.ANALYSIS_H
    pts = deque()
    tried = []
    hw_used = hw
    t0 = time.monotonic()
    part = str(out_path) + ".part"
    t_base = float(getattr(info, "start_time", 0.0) or 0.0)
    header = {"version": VERSION, "kind": "activity", "file": os.path.basename(
        path), "mode": mode, "step": step if step else 2.0, "grid": GRID,
        "levels": LEVELS, "cols": COLS, "analysis_size": [w, h],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "identity": identity or {}, "duration": getattr(info, "duration", 0)}
    while True:
        tried.append(hw_used or "cpu")
        argv = decodeargs.analysis_argv(ffbin.ffmpeg_path(), path, mode,
                                        hw_used)

        def on(line):
            if "showinfo" in line:
                m = _PTS.search(line)
                if m:
                    pts.append(float(m.group(1)) - t_base)
                    return True
            return False
        child = ffbin.Child(argv, on_stderr=on, name="analyse",
                            priority=priority)
        header["hw"] = hw_used or "cpu"
        wr = cachefile.Writer(part, header)
        an = Analyzer()
        ts, scs, lvs = [], [], []
        n = 0
        gaps = []
        last_t = None
        last_report = 0.0
        lim = max(3 * (step or 2.0), (step or 2.0) + 2.0)
        if step is None:
            lim = max(lim, 12.0)
        stopped = False
        try:
            while True:
                if stop is not None and stop():
                    stopped = True
                    break
                b = ffbin.read_exact(child.stdout, w * h)
                if not b or len(b) < w * h:
                    break
                t = None
                for _ in range(500):
                    if pts:
                        t = pts.popleft()
                        break
                    time.sleep(0.001)
                if t is None:
                    t = (last_t if last_t is not None else 0.0) + (step or 2.0)
                    log.debug("no pts for sample %d; estimated", n)
                if last_t is not None and t - last_t > lim:
                    gaps.append((last_t + (step or 2.0), t))
                    log.info("timestamp jump %.2f -> %.2f s in %s (not "
                             "analysed)", last_t, t, os.path.basename(path))
                if last_t is not None and t < last_t - 0.5:
                    log.warning("timestamps went BACKWARDS %.2f -> %.2f s in "
                                "%s", last_t, t, os.path.basename(path))
                last_t = t
                g = np.frombuffer(b, np.uint8).reshape(h, w)
                lv, sc = an.feed(g, t)
                ts.append(t)
                scs.append(sc)
                lvs.append(pack_levels(lv))
                n += 1
                if len(ts) >= BLOCK_SAMPLES:
                    wr.block(_block_bytes(ts, scs, lvs))
                    ts, scs, lvs = [], [], []
                now = time.monotonic()
                if progress is not None and now - last_report > 0.5:
                    last_report = now
                    progress({"stage": "movement", "t": t, "samples": n})
        finally:
            if ts:
                wr.block(_block_bytes(ts, scs, lvs))
            rc = child.wait(3)
            tail = child.tail()
            child.kill()
        if n == 0 and hw_used and not stopped:
            log.warning("analysis: %s decode gave no picture (%s); retrying "
                        "on the CPU", hw_used, tail)
            wr.abort()
            hw_used = ""
            pts.clear()
            continue
        break
    wall = time.monotonic() - t0
    footer = {"samples": n, "gaps": gaps, "wall_s": round(wall, 2),
              "exit": rc, "ffmpeg_said": tail[-400:], "stopped": stopped,
              "hw_tried": tried, "cache_bytes": wr.bytes,
              "first_t": None, "last_t": last_t}
    if stopped:
        wr.abort()
        try:
            os.unlink(part)
        except OSError:
            pass
        return footer
    if n == 0:
        wr.abort()
        try:
            os.unlink(part)
        except OSError:
            pass
        raise AnalysisFailed("no picture could be decoded%s" % (
            (": " + tail) if tail else ""))
    wr.end(footer)
    os.replace(part, str(out_path))
    log.info("analysis done %s: %d samples, %s, %.1f s wall, cache %d bytes",
             os.path.basename(path), n, mode, wall, wr.bytes)
    return footer
