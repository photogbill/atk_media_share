"""Track -- what the Review timeline shows: one file, or (Cameras) a reel of
chunks played back to back on the wall clock. Qt-free so it is testable.

Timeline seconds T: for a file, T is the position in the file; for a reel,
T is seconds since the reel's first chunk started (wall clock - reel start),
so a gap between chunks is a real stretch of the timeline, drawn as a gap.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import events as ev_mod
from . import sound as snd_mod


@dataclass
class Segment:
    offset: float                # T where this file starts
    opened: object               # service.Opened
    length: float

    @property
    def end(self):
        return self.offset + self.length


@dataclass
class Lanes:
    motion: tuple = None         # (T array, values, step)
    light: tuple = None
    sound: tuple = None          # (T, excess dB over floor, 0.1)
    covered: list = field(default_factory=list)      # analysed T ranges
    sound_covered: list = field(default_factory=list)
    no_audio: bool = False
    spec: tuple = None           # (T, (n,64) uint8) for the strip
    events: list = field(default_factory=list)       # Event in T
    gaps: list = field(default_factory=list)         # (T0, T1, words)


class Track:
    def __init__(self, segments, gaps=(), wall0=None, kind="file",
                 label=""):
        self.segments = list(segments)
        self.gaps = list(gaps)              # (T0, T1, words)
        self.wall0 = wall0
        self.kind = kind
        self.label = label

    @classmethod
    def for_file(cls, opened):
        return cls([Segment(0.0, opened, opened.duration)], (),
                   opened.start_epoch, "file", opened.path.name)

    @classmethod
    def for_reel(cls, reel, opened_list):
        segs = []
        for c, o in zip(reel.chunks, opened_list):
            segs.append(Segment(c.start - reel.start, o,
                                o.duration or c.duration))
        gaps = [(g.start - reel.start, g.end - reel.start, g.words())
                for g in reel.gaps]
        return cls(segs, gaps, reel.start, "reel", reel.label)

    @property
    def length(self):
        return max((s.end for s in self.segments), default=0.0)

    def locate(self, T):
        """T -> (segment index, position in that file) or (None, gap)."""
        for i, s in enumerate(self.segments):
            if s.offset - 1e-6 <= T < s.end - 1e-6:
                return i, T - s.offset
        for g in self.gaps:
            if g[0] <= T < g[1]:
                return None, g
        if self.segments and T >= self.segments[-1].end - 1e-6:
            s = self.segments[-1]
            return len(self.segments) - 1, max(0.0, s.length - 0.05)
        if self.segments:
            return 0, 0.0
        return None, None

    def T_of(self, idx, pos):
        return self.segments[idx].offset + float(pos)

    def wall(self, T):
        return None if self.wall0 is None else self.wall0 + T

    def gap_between(self, Ta, Tb):
        lo, hi = sorted((Ta, Tb))
        for g in self.gaps:
            if g[0] < hi and g[1] > lo:
                return g
        return None

    def next_segment_start(self, idx):
        """T where the segment after idx starts, or None."""
        return self.segments[idx + 1].offset if idx + 1 < len(
            self.segments) else None

    # -- lanes ---------------------------------------------------------------
    def lanes(self, params, kinds=("motion", "light", "sound", "brief")):
        L = Lanes(gaps=list(self.gaps))
        mt, mv, lt, lv, st, sv, sp = [], [], [], [], [], [], []
        step = 0.25
        any_audio = False
        all_none = True
        for s in self.segments:
            o = s.opened
            a = getattr(o, "activity", None)
            if a is not None and len(a.t):
                m, l_, _x, _y = ev_mod.scores(a, params)
                tt = a.t + s.offset
                mt.append(tt)
                mv.append(m)
                lt.append(tt)
                lv.append(l_)
                step = a.step
                L.covered += [(x + s.offset, y + s.offset)
                              for x, y in a.analysed_ranges()]
            snd = getattr(o, "sound", None)
            if snd is not None:
                all_none = False
                if snd.has_audio and len(snd.t):
                    any_audio = True
                    exc = snd.rms - snd.floor()
                    exc = np.where(snd.rms > snd_mod.SILENT_DB, exc, -60)
                    st.append(snd.t + s.offset)
                    sv.append(exc.astype(np.float32))
                    sp.append(snd.spec)
                    L.sound_covered.append((float(snd.t[0]) + s.offset,
                                            float(snd.t[-1]) + 0.1 +
                                            s.offset))
            elif getattr(getattr(o, "info", None), "has_audio", True) is \
                    False:
                all_none = False
            for e in o.events(params, kinds):
                e.start += s.offset
                e.end += s.offset
                e.peak_t += s.offset
                L.events.append(e)
        if mt:
            L.motion = (np.concatenate(mt), np.concatenate(mv), step)
            L.light = (np.concatenate(lt), np.concatenate(lv), step)
        if st:
            L.sound = (np.concatenate(st), np.concatenate(sv), 0.1)
            L.spec = (L.sound[0], np.concatenate(sp))
        L.no_audio = (not any_audio) and not all_none and not st
        if not any_audio:
            infos = [getattr(s.opened, "info", None) for s in self.segments]
            if infos and all(i is not None and not i.has_audio
                             for i in infos):
                L.no_audio = True
        L.events.sort(key=lambda e: e.start)
        return L

    def notes(self):
        """[(T, Note, segment index)] across the track, time-ordered."""
        out = []
        for i, s in enumerate(self.segments):
            b = getattr(s.opened, "book", None)
            if b is None:
                continue
            for n in b.notes():
                out.append((s.offset + n.t, n, i))
        out.sort(key=lambda x: x[0])
        return out


def _pick(e, kinds, labels):
    if e.kind not in kinds:
        return False
    if labels and e.kind in labels:
        return getattr(e, "label", "") in labels[e.kind]
    return True


def next_event(evs, T, kinds, forward=True, eps=0.3, labels=None):
    """The next (or previous) event start from T among `kinds`. `labels`
    ({kind: set of labels}) narrows a kind -- e.g. only Face group B."""
    cand = [e for e in evs if _pick(e, kinds, labels)]
    if forward:
        nxt = [e for e in cand if e.start > T + eps]
        return min(nxt, key=lambda e: e.start) if nxt else None
    prv = [e for e in cand if e.start < T - eps]
    return max(prv, key=lambda e: e.start) if prv else None


def activity_plan(evs, kinds, pad=3.0, labels=None):
    """Merged [start-pad, end+pad] windows of the events of `kinds` -- what
    activity-only playback plays."""
    w = sorted((max(0.0, e.start - pad), e.end + pad) for e in evs
               if _pick(e, kinds, labels))
    out = []
    for a, b in w:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
