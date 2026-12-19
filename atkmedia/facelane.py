"""Faces at event peaks -- GROUPING ONLY.

Media never names anybody. At each motion event's peak (and half a second
either side) a picture is grabbed by an ffmpeg child and handed to a
`detect(img_bgr) -> [{"score","box","vector","crop"}]` the host injects
(ATK's YuNet + SFace engine, CPU, offline). Each usable face is kept as a
*sighting*: time, box, detector confidence, its embedding and the aligned
crop. Grouping is done later, over whatever scope the analyst picks (this
file, this night, this night on every camera), by the host's clustering
(ATK's average-linkage `faces.cluster_faces`); the result is a set of
ordinal labels -- "Face group A" -- written back beside each video.

There is no gallery, no enrolment and no 1:N search here, by design: a
group is a PROPOSAL that these crops look alike, never an identification.

Files (beside the video's other sidecar files):
    <video>.faces.jsonl       append-only: {"op":"face",...} sightings and
                              {"op":"looked","t":..} per event peak
    <video>.facegroups.json   {"scope","made","labels":{sighting id:label}}
    <data>/faces/<scope>.json the scope's summary (groups and members)

Standard library + numpy only. Worker threads only.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import thumbs
from .logging_setup import get_logger
from .sidecar import read_json, write_atomic

log = get_logger("faces")

MAX_PER_FILE = 150          # event peaks looked at per file
OFFSETS = (0.0, -0.5, 0.5)  # seconds around each peak
MAX_SIDE = 1920             # grab at the file's own size, capped
SAME_IN_EVENT = 0.30        # cosine distance: the same face twice in one
                            # event is kept once (the sharper detection)
CAVEAT_SHORT = ("A face group is a proposal that these crops look alike - "
                "never an identification. Nothing here names anybody.")


@dataclass
class Sighting:
    id: str
    t: float                    # seconds into the file
    box: tuple = ()
    score: float = 0.0
    vector: list = field(default_factory=list)
    crop: str = ""              # relative to the sidecar's visible folder
    ev_start: float = 0.0
    ev_end: float = 0.0
    found: str = ""
    group: str = ""             # filled from <video>.facegroups.json

    @property
    def width_px(self):
        return int(self.box[2]) if len(self.box) >= 4 else 0

    def to_json(self):
        d = asdict(self)
        d.pop("group", None)
        return d


def _cos(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b)) / (na * nb)


class FaceBook:
    def __init__(self, sidecar):
        self.sc = sidecar
        self.path = Path(sidecar.faces)
        self.groups_path = Path(sidecar.facegroups)
        self._lock = threading.Lock()

    def _append(self, rec):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()

    def _lines(self):
        out = []
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        log.warning("bad line in %s (a crash mid-write?)",
                                    self.path.name)
        except FileNotFoundError:
            pass
        return out

    def groups(self):
        return read_json(self.groups_path, {}) or {}

    def all(self):
        labels = (self.groups().get("labels") or {})
        out = []
        for r in self._lines():
            if r.get("op") != "face":
                continue
            r = {k: v for k, v in r.items() if k != "op"}
            try:
                s = Sighting(**{k: r[k] for k in Sighting.__dataclass_fields__
                                if k in r})
            except TypeError:
                continue
            s.box = tuple(s.box or ())
            s.group = labels.get(s.id, "")
            out.append(s)
        out.sort(key=lambda s: s.t)
        return out

    def looked_at(self):
        return {round(float(r.get("t", -1)), 1) for r in self._lines()
                if r.get("op") == "looked"}

    def add(self, s):
        self._append(dict(s.to_json(), op="face"))

    def mark_looked(self, t, n):
        self._append({"op": "looked", "t": round(float(t), 2), "faces": n,
                      "at": time.strftime("%Y-%m-%d %H:%M:%S")})

    def set_groups(self, labels, scope, made=None):
        write_atomic(self.groups_path, json.dumps(
            {"scope": scope, "made": made or time.strftime(
                "%Y-%m-%d %H:%M:%S"), "labels": dict(labels),
             "caveat": CAVEAT_SHORT}, indent=1, sort_keys=True))


def grab_size(info):
    w = int(getattr(info, "width", 0) or 1280)
    h = int(getattr(info, "height", 0) or 720)
    k = min(1.0, MAX_SIDE / float(max(w, h)))
    w2, h2 = max(2, int(w * k) // 2 * 2), max(2, int(h * k) // 2 * 2)
    return w2, h2


def find_faces(opened, events, detect, *, stop=None, progress=None,
               max_n=MAX_PER_FILE, offsets=OFFSETS):
    """Look for faces at each motion event's peak. Events already looked at
    are skipped (so a stopped job resumes). -> number of new sightings."""
    sc = opened.sidecar
    if sc is None:
        raise RuntimeError("this file has no notes folder yet")
    book = FaceBook(sc)
    seen = book.looked_at()
    evs = [e for e in events if e.kind in ("motion", "person")
           and round(e.peak_t, 1) not in seen]
    # a person suggestion and its motion event share a peak: look once
    uniq, peaks = [], set()
    for e in evs:
        k = round(e.peak_t, 1)
        if k not in peaks:
            peaks.add(k)
            uniq.append(e)
    evs = uniq[:max_n]
    size = grab_size(getattr(opened, "info", None))
    dur = float(getattr(opened, "duration", 0) or 0)
    new = 0
    for i, e in enumerate(evs):
        if stop is not None and stop():
            break
        kept = []
        for dt in offsets:
            t = e.peak_t + dt
            if dur:
                t = min(max(0.0, t), max(0.0, dur - 0.05))
            img = thumbs.grab(opened.path, t, size)
            if img is None:
                continue
            try:
                found = detect(img) or []
            except Exception as ex:                      # noqa: BLE001
                log.warning("face detector failed at %.1f s: %s", t, ex)
                continue
            for f in found:
                vec = list(f.get("vector") or ())
                if len(vec) < 8:
                    continue                    # detected but not usable
                twin = next((k for k in kept if _cos(k[0]["vector"], vec)
                             < SAME_IN_EVENT), None)
                if twin is not None:
                    if f.get("score", 0) <= twin[0].get("score", 0):
                        continue
                    kept.remove(twin)
                kept.append((dict(f, vector=vec), t))
        n = 0
        for f, t in kept:
            sid = uuid.uuid4().hex[:10]
            crop = ""
            data = f.get("crop") or b""
            if data:
                try:
                    d = sc.thumbs_dir()
                    name = "face_%010.2f_%s.png" % (t, sid)
                    (d / name).write_bytes(data)
                    crop = str((d / name).relative_to(sc.visible)).replace(
                        "\\", "/")
                except (OSError, ValueError):
                    crop = ""
            book.add(Sighting(sid, round(t, 3),
                              tuple(int(v) for v in f.get("box") or ()),
                              round(float(f.get("score", 0)), 4),
                              [round(float(v), 6) for v in f["vector"]],
                              crop, round(e.start, 2), round(e.end, 2),
                              time.strftime("%Y-%m-%d %H:%M:%S")))
            n += 1
        book.mark_looked(e.peak_t, n)
        new += n
        if progress is not None:
            progress("looked for faces at %d of %d events (%d found)" % (
                i + 1, len(evs), new), (i + 1) / max(1, len(evs)))
    log.info("faces: %d new sighting(s) in %s (%d events)", new,
             opened.path.name, len(evs))
    return new


# -- grouping ---------------------------------------------------------------
def scope_key(words):
    return hashlib.sha1(words.encode("utf-8")).hexdigest()[:16]


def ordinal(n):
    """0 -> A, 25 -> Z, 26 -> AA ..."""
    s = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def label_groups(clusters, when_of):
    """`clusters`: list of lists of member keys, from the host's clustering.
    Groups of two or more are lettered by first appearance ("Face group A");
    a face seen once keeps its own label ("Seen once 1") -- shown, not
    hidden: the one-off face is often the interesting one.
    -> (labels {key: label}, ordered [(label, [keys])])."""
    multi = sorted((c for c in clusters if len(c) > 1),
                   key=lambda c: min(when_of(k) for k in c))
    single = sorted((c for c in clusters if len(c) == 1),
                    key=lambda c: when_of(c[0]))
    labels, order = {}, []
    for i, c in enumerate(multi):
        lab = "Face group " + ordinal(i)
        order.append((lab, sorted(c, key=when_of)))
    for i, c in enumerate(single):
        order.append(("Seen once %d" % (i + 1), list(c)))
    for lab, keys in order:
        for k in keys:
            labels[k] = lab
    return labels, order


def save_scope(data_root, scope_words, order, members, caveat):
    """The scope's summary, for the group list. `members`: {key: dict}."""
    d = Path(data_root) / "faces"
    d.mkdir(parents=True, exist_ok=True)
    out = {"scope": scope_words, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
           "caveat": caveat,
           "groups": [{"label": lab, "members": [members[k] for k in keys
                                                  if k in members]}
                      for lab, keys in order]}
    p = d / (scope_key(scope_words) + ".json")
    write_atomic(p, json.dumps(out, indent=1, sort_keys=True))
    return p, out


def load_scope(data_root, scope_words):
    return read_json(Path(data_root) / "faces" /
                     (scope_key(scope_words) + ".json"), None)


def face_events(sightings, offset=0.0):
    """Sightings -> Event (kind "face") for the lane and E-stepping."""
    from .events import Event
    out = []
    for s in sightings:
        out.append(Event(s.t - 0.6 + offset, s.t + 0.6 + offset, "face",
                         float(s.score), s.t + offset,
                         label=s.group or "not grouped yet"))
    out.sort(key=lambda e: e.start)
    return out


def group_scope(items, cluster, data_root, scope_words, caveat="",
                progress=None):
    """Group every face found in `items` into proposals.

    `items`: [(opened, camera_label)] -- each opened file with its sidecar
    and faces already found (files not looked at are simply absent).
    `cluster(sightings) -> [[index, ...], ...]`: the host's clustering over
    the usable sightings it is given (ATK's average linkage). Labels are
    written beside each video and the scope summary into <data>/faces/.
    -> (summary dict, number of files, number of faces)."""
    flat, owner = [], []
    for oi, (o, cam) in enumerate(items):
        for s in getattr(o, "faces", None) or []:
            flat.append(s)
            owner.append((oi, cam))
    if progress:
        progress("grouping %d face(s) from %d file(s)" % (len(flat),
                                                          len(items)))
    clusters = cluster(flat) if flat else []
    seen = {i for c in clusters for i in c}
    clusters = [list(c) for c in clusters] + [[i] for i in range(len(flat))
                                               if i not in seen]

    def when(i):
        o = items[owner[i][0]][0]
        w = o.wall(flat[i].t) if hasattr(o, "wall") else None
        return w if w is not None else owner[i][0] * 1e6 + flat[i].t

    labels, order = label_groups(clusters, when)
    members, per_video = {}, {}
    for i, s in enumerate(flat):
        oi, cam = owner[i]
        o = items[oi][0]
        crop = ""
        if s.crop and o.sidecar is not None:
            crop = str(Path(o.sidecar.visible) / s.crop)
        members[i] = {"video": str(o.path), "camera": cam, "t": s.t,
                      "wall": o.wall(s.t) if hasattr(o, "wall") else None,
                      "crop": crop, "score": s.score, "id": s.id,
                      "ev": [s.ev_start, s.ev_end]}
        per_video.setdefault(oi, {})[s.id] = labels[i]
        s.group = labels[i]
    made = time.strftime("%Y-%m-%d %H:%M:%S")
    for oi, (o, _cam) in enumerate(items):
        if o.sidecar is None or not (getattr(o, "faces", None) or []):
            continue
        try:
            FaceBook(o.sidecar).set_groups(per_video.get(oi, {}),
                                           scope_words, made)
        except OSError:
            log.warning("could not write face groups beside %s", o.path,
                        exc_info=True)
    _p, out = save_scope(data_root, scope_words, order, members,
                         caveat or CAVEAT_SHORT)
    log.info("faces grouped: %s -> %d group(s) of 2+, %d seen once, %d "
             "face(s)", scope_words,
             sum(1 for _l, k in order if len(k) > 1),
             sum(1 for _l, k in order if len(k) == 1), len(flat))
    return out, len(items), len(flat)
