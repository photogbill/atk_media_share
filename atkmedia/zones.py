"""Ignore and watch zones (plan M7): rectangles or polygons drawn on the
picture in 0..1 frame coordinates, turned into 32x32 cell masks. Saved per
camera (Cameras), per source/folder, with a per-video override; applied to
the cache at draw time -- instant.

A zone dict: {"kind": "rect", "x": .., "y": .., "w": .., "h": ..} or
{"kind": "poly", "points": [[x, y], ...]}; optional "label".

Presets are nothing but sets of the M3 draw-time numbers.
"""
from __future__ import annotations

import numpy as np

from .activity import GRID

PRESETS = {
    "Day": {"level": 2, "min_blob": 2, "min_dur": 0.0, "merge_gap": 3.0,
            "brief_filter": False,
            "_tip": "Medium sensitivity, any size, any length."},
    "Night (IR)": {"level": 2, "min_blob": 2, "min_dur": 0.5,
                   "merge_gap": 4.0, "brief_filter": True,
                   "_tip": "Medium sensitivity; events under half a second "
                           "dropped; small, brief blobs (insects and webs in "
                           "the IR light) shown as faint ticks, not hidden."},
    "Outdoor (wind, rain)": {"level": 3, "min_blob": 4, "min_dur": 1.0,
                             "merge_gap": 5.0, "brief_filter": True,
                             "_tip": "Low sensitivity, bigger minimum blob "
                                     "(4 cells) and at least 1 s long, so "
                                     "leaves and rain fall away."},
}


def _poly_contains(px, py, pts):
    """Even-odd rule, vectorised over cell centres."""
    inside = np.zeros(px.shape, bool)
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        cond = ((yi > py) != (yj > py))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi
        inside ^= cond & (px < xint)
        j = i
    return inside


def cells_for(zone_list):
    """(32,32) bool: cells whose centre lies in any zone."""
    m = np.zeros((GRID, GRID), bool)
    c = (np.arange(GRID) + 0.5) / GRID
    px, py = np.meshgrid(c, c)
    for z in zone_list or []:
        try:
            if z.get("kind") == "poly":
                pts = [(float(a), float(b)) for a, b in z.get("points") or []]
                if len(pts) >= 3:
                    m |= _poly_contains(px, py, pts)
            else:
                x, y = float(z.get("x", 0)), float(z.get("y", 0))
                w, h = float(z.get("w", 0)), float(z.get("h", 0))
                m |= (px >= x) & (px < x + w) & (py >= y) & (py < y + h)
        except (TypeError, ValueError):
            continue
    return m


def preset_params(name, base=None):
    from .events import Params
    p = Params.from_json((base or Params()).to_json())
    for k, v in PRESETS.get(name, {}).items():
        if not k.startswith("_"):
            setattr(p, k, v)
    return p
