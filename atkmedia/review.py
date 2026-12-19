"""Reviewed state (plan M8): which parts of a video were actually played,
kept as merged ranges in the video's .json sidecar, plus "mark reviewed"."""
from __future__ import annotations


def merge(ranges, gap=0.6):
    out = []
    for a, b in sorted((float(a), float(b)) for a, b in ranges if b > a):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def covered(ranges, duration):
    if not duration:
        return 0.0
    return min(1.0, sum(b - a for a, b in merge(ranges)) / float(duration))


def add_watched(meta, a, b):
    rs = list(meta.get("watched") or [])
    rs.append([a, b])
    meta["watched"] = merge(rs)
    return meta


def state_words(meta, duration):
    if meta.get("reviewed"):
        return "reviewed"
    c = covered(meta.get("watched") or [], duration)
    if c >= 0.98:
        return "watched"
    if c > 0:
        return "%d%% watched" % int(c * 100)
    return ""
