"""MediaService -- the whole engine behind one Qt-free object. The host
(ATK's atk/core/atkmedia_host.py) builds one, passes in the roots and tools
it has, and the panel calls it FROM WORKER THREADS ONLY (rule 1). Nothing in
here touches Qt.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import (activity, events, ffbin, identity, library, notes, reels,
               review, sound, thumbs, timefmt, transcript, zones)
from .logging_setup import get_logger, setup_logging
from .paths import DataPaths
from .sidecar import SidecarStore, read_json, write_atomic, folder_writable
from .sources import FAMILY_LABEL, SourceBook

log = get_logger("service")


@dataclass
class Item:
    """One row in an item list: a video file or (Cameras) a reel."""
    kind: str                    # file | reel
    key: str                     # path, or "reel:<camera dir>|<day>"
    label: str
    source_id: str
    paths: list = field(default_factory=list)
    start_epoch: "float | None" = None
    duration: float = 0.0
    size: int = 0
    still_recording: bool = False
    playable: bool = True
    reason: str = ""
    reel: object = None          # reels.Reel for kind == reel
    group: str = ""              # "Clips & backups" for those


@dataclass
class Node:
    kind: str                    # dir | items
    label: str
    path: str
    source_id: str
    role: str = ""               # site | camera | host | folder


class Opened:
    """One open video file: probe, sidecar, notes, caches. Built off the GUI
    thread by MediaService.open_file()."""

    def __init__(self, svc, path, source=None, start_epoch=None):
        self.svc = svc
        self.path = Path(path)
        self.source = source
        self.info = None
        self.quick = None
        self.sha = ""
        self.sidecar = None
        self.book = None
        self.meta = {}
        self.start_epoch = start_epoch
        self.warning = ""
        self.activity = None
        self.sound = None
        self.suggestions = []
        self.faces = []          # facelane.Sighting (grouping only)
        self.audio = {}          # audiolab summary of the Forensics runs
        self._lock = threading.Lock()

    # caches -------------------------------------------------------------
    def reload_caches(self):
        sc = self.sidecar
        self.activity = None
        self.sound = None
        self.suggestions = []
        self.faces = []
        self.audio = {}
        if sc is None:
            return
        try:
            from .vision import SuggestionBook
            self.suggestions = SuggestionBook(sc).all()
        except Exception:                                # noqa: BLE001
            log.debug("suggestions unreadable", exc_info=True)
        try:
            from .facelane import FaceBook
            self.faces = FaceBook(sc).all()
        except Exception:                                # noqa: BLE001
            log.warning("face sightings unreadable", exc_info=True)
        try:
            from . import audiolab
            self.audio = audiolab.load(sc)
        except Exception:                                # noqa: BLE001
            log.warning("audio lab summary unreadable", exc_info=True)
        for attr, p, loader in (("activity", sc.activity, activity.load),
                                ("sound", sc.sound, sound.load)):
            for cand in (p, Path(str(p) + ".part")):
                if cand.is_file():
                    try:
                        setattr(self, attr, loader(cand))
                        break
                    except Exception:                    # noqa: BLE001
                        log.warning("cache unreadable %s", cand,
                                    exc_info=True)

    @property
    def duration(self):
        return float(getattr(self.info, "duration", 0) or 0)

    def wall(self, pos):
        return None if self.start_epoch is None else self.start_epoch + pos

    def events(self, params, kinds=("motion", "light", "sound", "brief",
                                    "person", "vehicle", "animal", "face",
                                    "voice", "faint", "vprint")):
        evs = []
        if self.activity is not None and len(self.activity.t):
            evs += events.find(self.activity, params,
                               [k for k in kinds if k in ("motion", "light")])
            if "brief" not in kinds:
                evs = [e for e in evs if e.kind != "brief"]
        if "sound" in kinds and self.sound is not None:
            evs += sound.find_events(self.sound,
                                     over_db=self.svc.sound_over_db)
        if self.suggestions and any(k in kinds for k in
                                    ("person", "vehicle", "animal")):
            from .vision import who_events
            evs += [e for e in who_events(self.suggestions) if e.kind in kinds]
        if self.faces and "face" in kinds:
            from .facelane import face_events
            evs += face_events(self.faces)
        if self.audio:
            from . import audiolab
            if "voice" in kinds:
                evs += audiolab.voice_events(self.audio)
            if "faint" in kinds:
                evs += audiolab.faint_events(self.audio)
            if "vprint" in kinds:
                evs += audiolab.vprint_events(self.audio)
        for e in evs:
            e.source = str(self.path)
        evs.sort(key=lambda e: e.start)
        return evs

    def analysed(self):
        return self.activity is not None and self.activity.complete


class MediaService:
    def __init__(self, data_root, *, segment_seconds=300.0, analyst="",
                 exts=library.DEFAULT_EXTS, split_hour=12):
        self.paths = DataPaths(data_root)
        setup_logging(self.paths.logs())
        self.sources = SourceBook(self.paths)
        self.store = SidecarStore(self.paths)
        self.segment_seconds = float(segment_seconds or 300.0)
        self.analyst = analyst
        self.exts = tuple(exts)
        self.split_hour = int(split_hour)
        self.sound_over_db = 12.0
        self.cue_s = notes.DEFAULT_CUE_S
        self._state = read_json(self.paths.state_file(), {}) or {}
        self._slock = threading.Lock()
        self.log_reader = None        # host: camera folder -> log records
        self.watch_reader = None      # host: () -> Watchstander entries
        self._ilock = threading.Lock()
        log.info("media service up; data root=%s", self.paths.root)

    # -- the notes index (Notes tab search without walking every folder) --
    def _index_file(self):
        return self.paths.root / "notes_index.json"

    def _index(self):
        return read_json(self._index_file(), {}) or {}

    def register_notes(self, sidecar, source_id=""):
        """Record where a video's notes journal is. Called whenever notes
        are written; the Notes tab reads only these journals."""
        key = str(sidecar.journal)
        with self._ilock:
            idx = self._index()
            cur = idx.get(key) or {}
            want = {"video": str(sidecar.video), "source_id": source_id or
                    cur.get("source_id", "")}
            if cur == want:
                return
            idx[key] = want
            write_atomic(self._index_file(), json.dumps(idx, indent=0))

    def rebuild_notes_index(self, sources=None, stop=None):
        """Walk every source for .atkmedia journals (and the data-root
        sidecars) and rewrite the index. Worker thread. -> count."""
        idx = {}
        for s in (sources if sources is not None else self.sources.all()):
            stack = [Path(s.root)]
            while stack:
                if stop is not None and stop():
                    return len(idx)
                d = stack.pop()
                hid = d / ".atkmedia"
                if hid.is_dir():
                    for j in hid.glob("*.notes.jsonl"):
                        idx[str(j)] = {"video": str(d / j.name[
                            : -len(".notes.jsonl")]), "source_id": s.id}
                try:
                    for c in d.iterdir():
                        if c.is_dir() and not c.is_symlink() and \
                                c.name.lower() not in library.SKIP_DIRS \
                                and not c.name.startswith("."):
                            stack.append(c)
                except OSError:
                    continue
        side = self.paths.sidecars(create=False)
        if side.is_dir():
            for j in side.glob("*/*/*.notes.jsonl"):
                meta = read_json(Path(str(j)[: -len(".notes.jsonl")] +
                                      ".json"), {}) or {}
                idx[str(j)] = {"video": meta.get("path") or j.name[
                    : -len(".notes.jsonl")], "source_id": ""}
        with self._ilock:
            write_atomic(self._index_file(), json.dumps(idx, indent=0))
        log.info("notes index rebuilt: %d journal(s)", len(idx))
        return len(idx)

    # -- small persistent state (zones, presets, params) --------------------
    def state(self, key, default=None):
        with self._slock:
            return json.loads(json.dumps(self._state.get(key, default)))

    def set_state(self, key, value):
        with self._slock:
            self._state[key] = value
            data = json.dumps(self._state, indent=1)
        write_atomic(self.paths.state_file(), data)

    # -- zones: per camera folder / per source, per-video override --------
    def zone_scope(self, video, source=None):
        p = Path(video)
        if source is not None and source.kind == "cameras":
            return "camera:" + str(p.parent).lower()
        return "source:" + (source.id if source else str(p.parent).lower())

    def zones_for(self, video, source=None):
        ov = self.state("zones", {}).get("video:" + str(video).lower())
        if ov is not None:
            return ov, "this video"
        z = self.state("zones", {}).get(self.zone_scope(video, source))
        return (z or {"ignore": [], "watch": []}), (
            "this camera" if source is not None and source.kind == "cameras"
            else "this source")

    def save_zones(self, video, source, zdict, per_video=False):
        allz = self.state("zones", {})
        key = ("video:" + str(video).lower()) if per_video else \
            self.zone_scope(video, source)
        allz[key] = {"ignore": list(zdict.get("ignore") or []),
                     "watch": list(zdict.get("watch") or [])}
        self.set_state("zones", allz)
        log.info("zones saved for %s: %d ignore, %d watch", key,
                 len(allz[key]["ignore"]), len(allz[key]["watch"]))

    def clear_video_zones(self, video):
        allz = self.state("zones", {})
        allz.pop("video:" + str(video).lower(), None)
        self.set_state("zones", allz)

    # -- browsing (worker thread) ---------------------------------------------
    def browse(self, source, folder=None):
        """-> (nodes [Node], items [Item]) for one level of a source."""
        folder = Path(folder or source.root)
        if not folder.is_dir():
            return [], []
        dirs, vids = library.list_dir(folder, source.root, self.exts,
                                      self.segment_seconds + 30.0)
        nodes = [Node("dir", d.name, d.path, source.id) for d in dirs]
        if source.kind == "cameras":
            depth = len(folder.relative_to(Path(source.root)).parts) \
                if folder != Path(source.root) else 0
            for n in nodes:
                n.role = "site" if depth == 0 else "camera"
            direct, _others = reels.scan_camera_folder(folder)
            if direct:
                return nodes, self.camera_items(source, folder, vids)
        if source.kind == "storage":
            for n in nodes:
                n.role = "host" if folder == Path(source.root) else "folder"
        items = [self._file_item(source, v) for v in vids]
        return nodes, items

    def _file_item(self, source, v, group=""):
        ep = timefmt.name_start_epoch(v.name)
        return Item("file", v.path, v.name, source.id, [v.path], ep,
                    self._cached_duration(v.path), v.size, v.still_recording,
                    v.playable, v.reason, group=group)

    def _cached_duration(self, path):
        sc = self.store.locate(path) if folder_writable(Path(path).parent) \
            else None
        if sc is None:
            return 0.0
        m = sc.load_meta()
        return float((m.get("probe") or {}).get("duration") or 0.0)

    def camera_items(self, source, folder, vids=None):
        """A camera folder -> one reel per day (newest first) + clips and
        backups as their own items."""
        folder = Path(folder)
        direct, others = reels.scan_camera_folder(folder)
        writable = folder_writable(folder)
        idx = reels.DurationIndex(folder, self._probe_duration, writable)
        now = time.time()
        rows = []
        growing_s = self.segment_seconds + 30.0
        for st, p in direct:
            d = idx.get(p)
            try:
                mt = os.path.getmtime(p)
            except OSError:
                mt = 0
            grow = (now - mt) < growing_s
            if grow and not d:
                d = max(0.0, now - st)
            rows.append((st, p, d, grow))
        idx.save()
        recs = self._log_records(folder)
        items = []
        for r in reversed(reels.build_reels(rows, recs, self.split_hour,
                                            folder.name)):
            label = "%s night  ·  %s" % (r.day, r.label.split("  ", 1)[1])
            items.append(Item("reel", "reel:%s|%s" % (folder, r.day), label,
                              source.id, [c.path for c in r.chunks], r.start,
                              r.length, 0, any(c.still_recording
                                               for c in r.chunks), True, "",
                              reel=r))
        for st, p, tag in sorted(others, reverse=True):
            try:
                size = os.path.getsize(p)
                mt = os.path.getmtime(p)
            except OSError:
                size, mt = 0, 0
            it = Item("file", p, Path(p).name, source.id, [p], st,
                      self._cached_duration(p), size,
                      (now - mt) < growing_s, True, "",
                      group="Clips & backups")
            items.append(it)
        return items

    def reel_by_key(self, source, key):
        folder, day = key[len("reel:"):].rsplit("|", 1)
        for it in self.camera_items(source, folder):
            if it.kind == "reel" and it.key == key:
                return it
        return None

    def _probe_duration(self, path):
        try:
            return ffbin.probe(path).duration
        except ffbin.ProbeError:
            return 0.0

    def _log_records(self, folder):
        """The camera's recording log (markers, breaks): read here from the
        file atkwatch writes (<camid>__recording_log.jsonl) -- no atkwatch
        import needed."""
        if self.log_reader is not None:
            try:
                return self.log_reader(folder)
            except Exception:                            # noqa: BLE001
                log.debug("host log reader failed", exc_info=True)
        out = []
        for p in Path(folder).glob("*__recording_log.jsonl"):
            try:
                with open(p, encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        line = line.strip()
                        if line:
                            try:
                                out.append(json.loads(line))
                            except ValueError:
                                pass
            except OSError:
                continue
        return out

    # -- opening (worker thread) ----------------------------------------------
    def open_file(self, path, source=None, start_epoch=None, hash_now=True,
                  progress=None):
        """Probe (cached), locate the sidecar (hashing first when the folder
        is read-only), check identity, load notes and caches, import Wall
        markers. Worker thread only."""
        o = Opened(self, path, source, start_epoch)
        p = o.path
        o.quick = identity.Quick.of(p)
        writable = folder_writable(p.parent)
        if not writable or hash_now:
            if progress:
                progress("fingerprinting the file (SHA-256)")
            o.sha = identity.sha256_of(p)
        sc = self.store.locate(p, o.sha)
        o.sidecar = sc
        meta = sc.load_meta() if sc else {}
        state = identity.compare(meta.get("identity"), o.quick, o.sha)
        jr = notes.Journal(sc.journal) if sc else None
        has_notes = bool(jr and jr.lines())
        if state == "changed" and has_notes:
            o.warning = ("This file has changed since it was annotated: its "
                         "SHA-256 no longer matches the one recorded with "
                         "the notes. The notes are kept, but their times "
                         "may not fit any more.")
            log.warning("%s: %s", p, o.warning)
        probe = meta.get("probe")
        if not probe or state in ("touched", "changed", "new"):
            o.info = ffbin.probe(p)
            probe = o.info.to_json()
        else:
            o.info = ffbin.MediaInfo.from_json(probe)
        if o.start_epoch is None:
            o.start_epoch = timefmt.name_start_epoch(p.name)
        if state != "changed" or not has_notes:
            meta["identity"] = {"quick": o.quick.to_json(),
                                "sha256": o.sha or (meta.get("identity") or
                                                    {}).get("sha256", "")}
        meta["probe"] = probe
        meta["path"] = str(p)
        meta.setdefault("first_opened", time.strftime("%Y-%m-%d %H:%M:%S"))
        if self.analyst:
            al = set(meta.get("analysts") or [])
            al.add(self.analyst)
            meta["analysts"] = sorted(al)
        o.meta = meta
        if sc is not None:
            try:
                sc.save_meta(meta)
            except OSError:
                log.warning("could not save %s", sc.meta, exc_info=True)
            o.book = notes.NoteBook(
                sc, video_name=p.name,
                sha_fn=lambda: o.sha or (o.meta.get("identity") or {})
                .get("sha256", ""), duration=o.duration,
                start_epoch=o.start_epoch,
                source_label=(source.label if source else ""),
                cue_s=self.cue_s)
            sid = source.id if source is not None else ""
            o.book.on_change = lambda sc_, sid=sid: self.register_notes(
                sc_, sid)
            try:
                o.book.recover()
            except OSError:
                log.warning("notes recovery failed", exc_info=True)
            if sc.journal.exists():
                try:
                    self.register_notes(sc, sid)
                except OSError:
                    log.debug("notes index not updated", exc_info=True)
            if source is not None and source.kind == "cameras":
                try:
                    notes.import_markers(o.book, self._log_records(p.parent),
                                         p.name, o.start_epoch)
                except OSError:
                    log.warning("marker import failed", exc_info=True)
                try:
                    ents = self.watch_entries(p.parent.name)
                    if ents:
                        notes.import_watch(o.book, ents, o.start_epoch,
                                           o.duration)
                except OSError:
                    log.warning("Watchstander import failed", exc_info=True)
        o.reload_caches()
        log.info("opened %s (%s, %s)", p, sc.where_words if sc else "?",
                 "analysed" if o.analysed() else "not analysed")
        return o

    def transcript(self, o):
        extra = [o.sidecar.visible] if o.sidecar is not None else []
        return transcript.for_video(o.path, o.duration, o.start_epoch, extra)

    def save_watched(self, o, a, b):
        if o.sidecar is None or b <= a:
            return
        m = o.sidecar.load_meta()
        review.add_watched(m, a, b)
        o.meta["watched"] = m["watched"]
        o.sidecar.save_meta(m)

    def mark_reviewed(self, o, on=True):
        if o.sidecar is None:
            return
        o.meta = o.sidecar.update_meta(reviewed=bool(on), reviewed_by=(
            self.analyst if on else ""),
            reviewed_at=time.strftime("%Y-%m-%d %H:%M:%S") if on else "")

    def summary(self, path):
        """For the item list: (events, notes, reviewed words, sparkline
        (60,) or None). Cheap: reads the small caches only."""
        try:
            sc = self.store.locate(path) if folder_writable(
                Path(path).parent) else None
        except OSError:
            sc = None
        if sc is None:
            return None
        meta = sc.load_meta()
        dur = float((meta.get("probe") or {}).get("duration") or 0)
        n_notes = len(notes.Journal(sc.journal).notes()) \
            if sc.journal.exists() else 0
        evs, spark = 0, None
        if sc.activity.is_file():
            try:
                a = activity.load(sc.activity)
                p = self.params_for(path)
                evs = len([e for e in events.find(a, p)
                           if e.kind == "motion"])
                m, _l, _x, _y = events.scores(a, p)
                if len(a.t):
                    t1 = dur or float(a.t[-1])
                    spark, _cov = events.bins(m, a.t, float(a.t[0]),
                                              t1, 60, a.step)
            except Exception:                            # noqa: BLE001
                log.debug("summary failed for %s", path, exc_info=True)
        return {"events": evs, "notes": n_notes, "spark": spark,
                "reviewed": review.state_words(meta, dur),
                "analysed": sc.activity.is_file(), "duration": dur}

    def params_for(self, video, source=None):
        p = events.Params.from_json(self.state("params", {}) or {})
        z, _where = self.zones_for(video, source)
        p.ignore, p.watch = z.get("ignore") or [], z.get("watch") or []
        return p

    # -- analysis plumbing ----------------------------------------------------
    def job_spec(self, video, what=("movement", "sound")):
        """Spec for atkmedia.jobrun (needs the sidecar; hashes a read-only
        folder's file first). Worker thread."""
        p = Path(video)
        sha = "" if folder_writable(p.parent) else identity.sha256_of(p)
        sc = self.store.locate(p, sha)
        sc.base.mkdir(parents=True, exist_ok=True)
        q = identity.Quick.of(p)
        return {"video": str(p), "activity_out": str(sc.activity),
                "sound_out": str(sc.sound), "what": list(what),
                "identity": {"quick": q.to_json(), "sha256": sha}}

    def is_analysed(self, video):
        p = Path(video)
        if not folder_writable(p.parent):
            return False          # needs the hash; the queue checks again
        sc = self.store.locate(p)
        return sc is not None and sc.activity.is_file()

    def watch_entries(self, camera_folder_name):
        """Watchstander entries for one camera (matched on its recordings
        folder name, which atkwatch makes from the camera id)."""
        if self.watch_reader is None:
            return []
        try:
            ents = self.watch_reader() or []
        except Exception:                                # noqa: BLE001
            log.debug("watch reader failed", exc_info=True)
            return []
        want = _norm_cam(camera_folder_name)
        return [e for e in ents if _norm_cam(e.get("camera_id")) == want]

    def all_notes(self, sources=None, query="", tags=None, limit=5000,
                  stop=None, rescan=False):
        """Every note in every source (Notes tab). Reads only the journals
        the index knows (written as notes are made); rescan=True walks the
        sources first. -> [(source or None, video path, Note)]."""
        if rescan or not self._index_file().exists():
            self.rebuild_notes_index(sources, stop)
        q = (query or "").lower().strip()
        idx = self._index()
        out = []

        def match(n):
            if tags and not (set(tags) & set(n.tags or [])):
                return False
            if not q:
                return True
            blob = " ".join([n.text or ""] + list(n.tags or []) +
                            [n.author or ""]).lower()
            return all(w in blob for w in q.split())
        gone = []
        for jpath, rec in idx.items():
            if stop is not None and stop():
                break
            if not Path(jpath).is_file():
                gone.append(jpath)
                continue
            src = self.sources.get(rec.get("source_id") or "")
            for n in notes.Journal(jpath).notes():
                if match(n):
                    out.append((src, rec.get("video") or jpath, n))
                    if len(out) >= limit:
                        break
        if gone:
            with self._ilock:
                idx2 = self._index()
                for g in gone:
                    idx2.pop(g, None)
                write_atomic(self._index_file(), json.dumps(idx2, indent=0))
        out.sort(key=lambda r: (str(r[1]), r[2].t))
        return out

    def update_reel_carry(self, track):
        """Range notes that run on past the end of a chunk: each later chunk
        gets the carried part as a '(continued)' cue in its own .notes.srt
        (kept in its .json, so a rewrite keeps it). Worker thread."""
        if track.kind != "reel":
            return 0
        rows = track.notes()
        changed = 0
        for i, seg in enumerate(track.segments):
            carry = []
            for T, n, j in rows:
                if j >= i or n.t_end is None:
                    continue
                endT = track.segments[j].offset + float(n.t_end)
                if endT <= seg.offset + 0.05:
                    continue
                a = max(0.0, T - seg.offset)
                b = min(seg.length, endT - seg.offset)
                if b > a:
                    text = ((" ".join("[%s]" % t for t in n.tags) + " ")
                            if n.tags else "") + " ".join(
                                (n.text or "").split())
                    carry.append([round(a, 3), round(b, 3), text.strip()])
            o = seg.opened
            if o.sidecar is None or o.book is None:
                continue
            meta = o.sidecar.load_meta()
            if (meta.get("carry_cues") or []) != carry:
                meta["carry_cues"] = carry
                o.sidecar.save_meta(meta)
                o.book.regenerate()
                changed += 1
        return changed

def _norm_cam(name):
    import re
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")


__all__ = ["MediaService", "Opened", "Item", "Node", "FAMILY_LABEL",
           "zones"]


def write_day_digest(track, camera_dir=None):
    """M6: one generated markdown for a whole night of one camera,
    <camid>__YYYYMMDD.notes.md in the camera folder (or the data root's
    sidecar folder of the first chunk when the camera folder is read-only),
    every note in wall-clock order. -> path or None."""
    from .sidecar import folder_writable as _fw
    if track.kind != "reel" or not track.segments:
        return None
    first = track.segments[0].opened
    cam_dir = Path(camera_dir or first.path.parent)
    a = timefmt.atkwatch_name(first.path.name)
    camid = a[0] if a else cam_dir.name
    day = time.strftime("%Y%m%d", time.localtime(track.wall0 or 0))
    rows = track.notes()
    lines = ["# Notes - %s, night of %s" % (camid, time.strftime(
        "%Y-%m-%d", time.localtime(track.wall0 or 0))), "",
        "<!-- Generated by ATK Media from each chunk's notes. Edit notes in "
        "ATK: changes made here are overwritten. -->", "",
        "- Camera: %s" % camid,
        "- Reel: %s" % track.label, "- Notes: %d" % len(rows), ""]
    for T, n, i in rows:
        seg = track.segments[i]
        w = track.wall(T)
        tag = (" " + " ".join("[%s]" % t for t in n.tags)) if n.tags else ""
        lines.append("- **%s** · %s · %s%s %s%s" % (
            timefmt.wall(w) if w is not None else timefmt.hms2(T),
            seg.opened.path.name, timefmt.hms2(n.t), tag,
            " ".join((n.text or "").split()),
            (" - " + n.author) if n.author else ""))
    text = "\n".join(lines) + "\n"
    if _fw(cam_dir):
        out = cam_dir / ("%s__%s.notes.md" % (camid, day))
    elif first.sidecar is not None:
        out = first.sidecar.visible / ("%s__%s.notes.md" % (camid, day))
    else:
        return None
    write_atomic(out, text)
    log.info("day digest written: %s (%d notes)", out, len(rows))
    return out
