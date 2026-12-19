"""Reels (plan M6): one camera, one night, one timeline.

A camera folder (atkwatch: <recordings>/<site>/<camera id>/) holds direct
chunks named <camid>__YYYYmmdd_HHMMSS.mkv (the name IS the wall-clock
start), clips <camid>__<stamp>__<tag>.mkv and __live backups. Direct chunks
are grouped by DAY into reels -- noon to noon by default, so one night's
watch is one reel. Clips and backups are their own items (they overlap the
chunks and are never inside a reel).

The reel's timeline is wall-clock. Gaps: any stretch with no chunk, and
every break the recording log names ("gap" events), are listed and drawn.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import timefmt
from .logging_setup import get_logger
from .sidecar import HIDDEN, read_json, write_atomic

log = get_logger("reels")

GAP_TOLERANCE_S = 2.0


@dataclass
class Chunk:
    path: str
    start: float                 # wall-clock epoch (from the name)
    duration: float = 0.0        # from ffprobe (cached)
    still_recording: bool = False

    @property
    def end(self):
        return self.start + self.duration

    @property
    def name(self):
        return Path(self.path).name


@dataclass
class Gap:
    start: float
    end: float
    reason: str                  # "no recording" | the log's reason

    def words(self):
        return "gap: no recording %s-%s%s" % (
            timefmt.wall_time_only(self.start)[:5],
            timefmt.wall_time_only(self.end)[:5],
            "" if self.reason == "no recording" else " (%s)" % self.reason)


@dataclass
class Reel:
    camera: str
    day: str                     # YYYY-MM-DD of the evening the reel starts
    chunks: list = field(default_factory=list)
    gaps: list = field(default_factory=list)

    @property
    def start(self):
        return self.chunks[0].start if self.chunks else 0.0

    @property
    def end(self):
        return max(c.end for c in self.chunks) if self.chunks else 0.0

    @property
    def length(self):
        return self.end - self.start

    @property
    def label(self):
        return "%s  (%s - %s)" % (self.day, timefmt.wall_time_only(
            self.start)[:5], timefmt.wall_time_only(self.end)[:5])

    def locate(self, wall):
        """wall-clock epoch -> (chunk index, offset s) or (None, gap)."""
        for i, c in enumerate(self.chunks):
            if c.start - 1e-6 <= wall < c.end + 1e-6:
                return i, wall - c.start
        for g in self.gaps:
            if g.start <= wall < g.end:
                return None, g
        if self.chunks and wall < self.chunks[0].start:
            return 0, 0.0
        return (len(self.chunks) - 1, self.chunks[-1].duration) \
            if self.chunks else (None, None)

    def next_chunk_after(self, i):
        return i + 1 if i + 1 < len(self.chunks) else None

    def gap_between(self, wall_a, wall_b):
        """The first gap crossed going from wall_a to wall_b, or None."""
        lo, hi = sorted((wall_a, wall_b))
        for g in self.gaps:
            if g.start < hi and g.end > lo:
                return g
        return None


def day_of(epoch, split_hour=12):
    """The reel day: noon-to-noon by default (split_hour=0 -> midnight)."""
    return time.strftime("%Y-%m-%d",
                         time.localtime(float(epoch) - split_hour * 3600))


def scan_camera_folder(folder):
    """-> (direct chunks [(start, path)], others [(start, path, tag)]).
    The atkwatch name pattern decides; the folder is not otherwise trusted."""
    direct, others = [], []
    folder = Path(folder)
    try:
        names = sorted(p.name for p in folder.iterdir() if p.is_file())
    except OSError:
        return [], []
    for n in names:
        a = timefmt.atkwatch_name(n)
        if a is None or not n.lower().endswith((".mkv", ".mp4", ".ts")):
            continue
        cam, ep, tag = a
        if tag:
            others.append((ep, str(folder / n), tag))
        else:
            direct.append((ep, str(folder / n)))
    return direct, others


class DurationIndex:
    """Chunk durations cached in <camera folder>/.atkmedia/durations.json
    (or a dict in memory when the folder is read-only), keyed by name +
    size + mtime, so a night's reel opens without 144 probes."""

    def __init__(self, folder, probe_fn, writable=True):
        self.folder = Path(folder)
        self.probe_fn = probe_fn
        self.writable = writable
        self.file = self.folder / HIDDEN / "durations.json"
        self.data = read_json(self.file, {}) or {}
        self.dirty = False

    def get(self, path):
        p = Path(path)
        try:
            st = p.stat()
        except OSError:
            return 0.0
        key = "%s|%d|%d" % (p.name, st.st_size, int(st.st_mtime))
        if key in self.data:
            return float(self.data[key])
        d = 0.0
        try:
            d = float(self.probe_fn(str(p)) or 0.0)
        except Exception:                                # noqa: BLE001
            log.debug("duration probe failed for %s", p, exc_info=True)
        self.data[key] = d
        self.dirty = True
        return d

    def save(self):
        if self.dirty and self.writable:
            try:
                write_atomic(self.file, json.dumps(self.data, indent=0))
            except OSError:
                log.debug("durations index not saved", exc_info=True)
        self.dirty = False


def log_gaps(log_records):
    """Recording-log breaks ('gap' events with from/to) -> [Gap]."""
    out = []
    for r in log_records or []:
        if r.get("event") != "gap":
            continue
        try:
            a = time.mktime(time.strptime(r["from"], "%Y-%m-%d %H:%M:%S"))
            b = time.mktime(time.strptime(r["to"], "%Y-%m-%d %H:%M:%S"))
        except (KeyError, ValueError, OverflowError, TypeError):
            continue
        if b > a:
            out.append(Gap(a, b, str(r.get("reason") or "recording break")))
    return out


def build_reels(chunks, log_records=None, split_hour=12, camera=""):
    """[(start_epoch, path, duration, still_recording)] -> [Reel] by day,
    newest last, gaps filled in."""
    by_day = {}
    for start, path, dur, growing in sorted(chunks):
        c = Chunk(str(path), float(start), float(dur or 0.0), bool(growing))
        by_day.setdefault(day_of(start, split_hour), []).append(c)
    breaks = log_gaps(log_records)
    reels = []
    for day in sorted(by_day):
        cs = by_day[day]
        r = Reel(camera, day, cs)
        for a, b in zip(cs, cs[1:]):
            if b.start - a.end > GAP_TOLERANCE_S:
                r.gaps.append(Gap(a.end, b.start, "no recording"))
        lo, hi = r.start, r.end
        for g in breaks:
            if g.end > lo and g.start < hi:
                if not any(abs(x.start - g.start) < 1 and abs(x.end - g.end)
                           < 1 for x in r.gaps):
                    r.gaps.append(g)
        r.gaps.sort(key=lambda g: g.start)
        reels.append(r)
    return reels


def contiguous_named(files, tolerance=GAP_TOLERANCE_S * 5):
    """Folder sources: files whose names carry a date-time and that follow
    one another -> True when 'play these as one timeline' is worth
    offering. files: [(start_epoch, duration)]."""
    fs = sorted(f for f in files if f[0] is not None)
    if len(fs) < 2:
        return False
    ok = 0
    for (a, da), (b, _db) in zip(fs, fs[1:]):
        if abs(b - (a + da)) <= max(tolerance, 0.05 * da):
            ok += 1
    return ok >= max(1, (len(fs) - 1) // 2)


def reel_from(chunks, camera="", day=""):
    """One reel from [(start_epoch, path, duration, still_recording)]
    whatever the day -- 'play these as one timeline' for folder sources."""
    cs = [Chunk(str(p), float(st), float(d or 0.0), bool(g))
          for st, p, d, g in sorted(chunks)]
    r = Reel(camera, day or (day_of(cs[0].start) if cs else ""), cs)
    for a, b in zip(cs, cs[1:]):
        if b.start - a.end > GAP_TOLERANCE_S:
            r.gaps.append(Gap(a.end, b.start, "no recording"))
    return r
