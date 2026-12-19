"""Scores -> events, all at DRAW time from the cache (D11): moving the
sensitivity slider, the minimum blob or duration, or drawing an ignore zone
re-thresholds the cached cells instantly; nothing is re-decoded.

Two scores per sample:
  MOTION (local) -- a compact blob changed while the rest held: the most
      changed cells inside any 6x6 window, at or above the chosen level,
      outside ignore zones (inside watch zones, when any are drawn);
  LIGHT (global) -- most of the frame changed together, or the frame-wide
      shift was large: headlights, IR cut filter, a light switched on.
      Shown on its own lane and NEVER counted as motion: motion is not
      scored on a LIGHT sample or the one after it (the model is catching
      up there).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .activity import BLOB_WIN, C, GRID, window_max

#: what each sensitivity setting means, in plain words
SENSITIVITY = {1: "High -- a cell counts at 3x its own noise",
               2: "Medium -- 5x its own noise (default)",
               3: "Low -- 8x its own noise"}


@dataclass
class Params:
    level: int = 2               # 1 = 3 sigma, 2 = 5 sigma, 3 = 8 sigma
    min_blob: int = 2            # cells inside the 6x6 window
    min_dur: float = 0.0         # seconds; 0 = a single sample counts
    merge_gap: float = 3.0       # join events closer than this (s)
    light_shift: float = 6.0     # frame-wide shift, in noise units
    light_frac: float = 0.45     # or this fraction of cells changed at once
    brief_filter: bool = False   # M7 "brief and blurry" (night insects)
    brief_max_s: float = 0.6     # ... lasts no longer than this
    brief_max_blob: int = 3      # ... and is no bigger than this
    ignore: list = field(default_factory=list)   # zones (zones.py dicts)
    watch: list = field(default_factory=list)

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, d):
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p

    def key(self):
        import json
        return json.dumps(self.to_json(), sort_keys=True)


@dataclass
class Event:
    start: float
    end: float
    kind: str                    # motion | light | sound | brief
    peak: float
    peak_t: float
    where: tuple = (0.5, 0.5)    # (x, y) 0..1 in the frame, at the peak
    source: str = ""             # file the event is in (reels)
    label: str = ""              # face group / voice status / profile

    def to_json(self):
        return asdict(self)


def cell_mask(params):
    """(32,32) bool: True = this cell counts."""
    from . import zones
    m = np.ones((GRID, GRID), bool)
    if params.watch:
        m = zones.cells_for(params.watch)
    if params.ignore:
        m &= ~zones.cells_for(params.ignore)
    return m


def scores(act, params):
    """-> (motion (n,), light (n,), cx (n,), cy (n,)) for a loaded Activity.
    motion is the window count (0..36); light is >= 1.0 on a LIGHT sample."""
    n = len(act.t)
    if n == 0:
        z = np.zeros(0)
        return z, z, z, z
    mask = cell_mask(params)
    # memo per cache: min blob / min length / merge do not change the
    # scores, so moving those sliders costs nothing at all
    key = (int(params.level), mask.tobytes(), float(params.light_shift),
           float(params.light_frac), n)
    memo = act.__dict__.setdefault("_score_memo", {})
    if key in memo:
        return memo[key]
    lv = act.levels
    changed = (lv >= int(params.level)) & mask[None]
    cnt, cy, cx = window_max(changed)
    sc = act.sc
    light = np.maximum(np.abs(sc[:, C["shift"]]) / max(1e-6,
                                                       params.light_shift),
                       sc[:, C["raw_frac"]] / max(1e-6, params.light_frac))
    is_light = light >= 1.0
    block = is_light.copy()
    block[1:] |= is_light[:-1]
    motion = np.where(block, 0, cnt).astype(np.float32)
    out = (motion, light.astype(np.float32), cx, cy)
    if len(memo) > 8:
        memo.clear()
    memo[key] = out
    return out


def _runs(on):
    """(start_idx, end_idx_inclusive) runs of True."""
    if len(on) == 0:
        return []
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0] - 1
    return list(zip(starts, ends))


def _make(act, on, values, kind, params, cx=None, cy=None, merge=True):
    t = act.t
    step = act.step
    out = []
    for a, b in _runs(on):
        seg = values[a:b + 1]
        k = int(seg.argmax()) + a
        ev = Event(float(t[a]), float(t[b]) + step, kind, float(values[k]),
                   float(t[k]),
                   (float(cx[k]) if cx is not None else 0.5,
                    float(cy[k]) if cy is not None else 0.5))
        out.append(ev)
    if merge and params.merge_gap > 0:
        merged = []
        for ev in out:
            if merged and ev.start - merged[-1].end <= params.merge_gap:
                m = merged[-1]
                m.end = max(m.end, ev.end)
                if ev.peak > m.peak:
                    m.peak, m.peak_t, m.where = ev.peak, ev.peak_t, ev.where
            else:
                merged.append(ev)
        out = merged
    return [e for e in out if (e.end - e.start) >= params.min_dur - 1e-9]


def find(act, params, kinds=("motion", "light")):
    """Events in one file's activity cache, time-ordered."""
    motion, light, cx, cy = scores(act, params)
    evs = []
    if "motion" in kinds:
        if params.brief_filter:
            # nothing hidden: everything that changed at all becomes an
            # event; the small and brief ones become faint "brief" ticks
            loose = Params.from_json(params.to_json())
            loose.min_dur = 0.0
            raw = _make(act, motion >= 1, motion, "motion", loose, cx, cy)
            for e in raw:
                small = e.peak < max(1, int(params.min_blob))
                short = (e.end - e.start) < params.min_dur - 1e-9
                bug = ((e.end - e.start) <= params.brief_max_s and
                       e.peak <= params.brief_max_blob)
                if small or short or bug:
                    e.kind = "brief"
                evs.append(e)
        else:
            on = motion >= max(1, int(params.min_blob))
            evs += _make(act, on, motion, "motion", params, cx, cy)
    if "light" in kinds:
        evs += _make(act, light >= 1.0, light, "light", params)
    evs.sort(key=lambda e: (e.start, e.kind))
    return evs


def heat(act, params, t0=None, t1=None):
    """(32,32) float: how often each cell changed over [t0, t1) -- shows the
    operator where to draw a zone. Ignores LIGHT samples."""
    if len(act.t) == 0:
        return np.zeros((GRID, GRID), np.float32)
    s = np.ones(len(act.t), bool)
    if t0 is not None:
        s &= act.t >= t0
    if t1 is not None:
        s &= act.t < t1
    _m, light, _x, _y = scores(act, params)
    s &= light < 1.0
    if not s.any():
        return np.zeros((GRID, GRID), np.float32)
    ch = act.levels[s] >= int(params.level)
    return ch.mean(0).astype(np.float32)


def bins(values, t, t0, t1, width, step):
    """Min/max per pixel column so a one-second event is still a visible tick
    on an eight-hour view. -> (mx (width,), covered (width,) bool)."""
    mx = np.zeros(width, np.float32)
    cov = np.zeros(width, bool)
    if len(t) == 0 or t1 <= t0 or width <= 0:
        return mx, cov
    span = (t1 - t0) / width
    s = (t >= t0 - step) & (t < t1)
    if not s.any():
        return mx, cov
    tt = t[s]
    vv = values[s]
    a = np.clip(((tt - t0) / span).astype(np.int64), 0, width - 1)
    b = np.clip(((tt + step - t0) / span).astype(np.int64), 0, width - 1)
    np.maximum.at(mx, a, vv)
    # a sample also covers its own duration; mark its span covered
    for col_a, col_b in zip(a, b):
        cov[col_a:col_b + 1] = True
    long = b > a
    if long.any():
        for col_a, col_b, v in zip(a[long], b[long], vv[long]):
            mx[col_a:col_b + 1] = np.maximum(mx[col_a:col_b + 1], v)
    return mx, cov


__all__ = ["Params", "Event", "scores", "find", "heat", "bins",
           "cell_mask", "SENSITIVITY", "BLOB_WIN"]
