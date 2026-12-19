"""Notes (plan M4, Bill's core ask): a timestamped notes journal per video
and the two files written from it -- a markdown file for reading and an SRT
subtitle file that plays in any player.

The journal (.notes.jsonl) is the truth: append-only lines of add / edit /
delete, each with an id, the author, and when it was written. The .md and
.srt are regenerated from it after every change (temp file + rename), and
regenerated from the same journal they are byte-identical. A crash between
the journal append and the rewrite is repaired at the next open: the .md
carries the journal's digest, and a mismatch means "rewrite".

The time of a note is the playhead AT THE KEYPRESS, not when typing ends.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import timefmt
from .logging_setup import get_logger
from .sidecar import write_atomic

log = get_logger("notes")

STARTER_TAGS = {"Person": "#e74c3c", "Vehicle": "#e67e22",
                "Sound": "#3498db", "Door": "#9b59b6", "Animal": "#27ae60",
                "Nothing": "#7f8c8d", "Follow up": "#f1c40f",
                "Wall marker": "#1abc9c", "Watchstander": "#16a085",
                "Watch hit": "#c0392b", "Watch motion": "#d35400",
                "Watch audio": "#2980b9", "Watch sweep": "#7f8c8d",
                "Watch fault": "#8e44ad", "Watch": "#16a085"}
DEFAULT_CUE_S = 5.0
MD_MARK = "<!-- atkmedia journal %s -->"


@dataclass
class Note:
    id: str
    t: float                       # seconds into the file (the keypress)
    text: str = ""
    tags: list = field(default_factory=list)
    t_end: "float | None" = None   # range notes
    author: str = ""
    written: str = ""
    edited: str = ""
    wall: "float | None" = None    # wall-clock epoch of t, when known
    snapshot: str = ""             # path relative to the .md
    source: str = ""               # "marker:<key>", "transcript", ""

    def to_json(self):
        return asdict(self)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Journal:
    """One video's notes journal. Thread-safe."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def lines(self):
        out = []
        try:
            with open(self.path, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        log.warning("journal %s line %d unreadable (kept, "
                                    "skipped)", self.path, i + 1)
        except FileNotFoundError:
            return []
        return out

    def digest(self):
        try:
            return hashlib.sha256(self.path.read_bytes()).hexdigest()[:16]
        except FileNotFoundError:
            return "empty"

    def _append(self, rec):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n"
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        return rec

    # -- operations ---------------------------------------------------------
    def add(self, t, text="", tags=(), t_end=None, author="", wall=None,
            snapshot="", source="", note_id=None):
        rec = {"op": "add", "id": note_id or uuid.uuid4().hex[:12],
               "t": round(float(t), 3), "text": str(text or ""),
               "tags": list(tags or []),
               "t_end": None if t_end is None else round(float(t_end), 3),
               "author": author, "written": _now(),
               "wall": wall, "snapshot": snapshot, "source": source}
        self._append(rec)
        log.info("note added %s at %.3f s %s", rec["id"], rec["t"],
                 rec["tags"])
        return rec["id"]

    def edit(self, note_id, author="", **fields):
        allowed = {"t", "text", "tags", "t_end", "snapshot", "wall"}
        rec = {"op": "edit", "id": note_id, "author": author,
               "written": _now()}
        for k, v in fields.items():
            if k in allowed:
                rec[k] = v
        self._append(rec)
        log.info("note edited %s: %s", note_id, sorted(rec))
        return note_id

    def delete(self, note_id, author=""):
        self._append({"op": "delete", "id": note_id, "author": author,
                      "written": _now()})
        log.info("note deleted %s", note_id)

    # -- state --------------------------------------------------------------
    def notes(self, include_deleted=False):
        by = {}
        order = []
        deleted = set()
        for r in self.lines():
            nid = r.get("id")
            if not nid:
                continue
            op = r.get("op")
            if op == "add":
                n = Note(id=nid, t=float(r.get("t") or 0.0),
                         text=r.get("text") or "", tags=r.get("tags") or [],
                         t_end=r.get("t_end"), author=r.get("author") or "",
                         written=r.get("written") or "", wall=r.get("wall"),
                         snapshot=r.get("snapshot") or "",
                         source=r.get("source") or "")
                by[nid] = n
                order.append(nid)
                deleted.discard(nid)
            elif op == "edit" and nid in by:
                n = by[nid]
                for k in ("t", "text", "tags", "t_end", "snapshot", "wall"):
                    if k in r:
                        setattr(n, k, r[k])
                n.edited = r.get("written") or ""
                if r.get("author") and r["author"] not in (n.author or ""):
                    n.author = (n.author + "/" + r["author"]).strip("/")
            elif op == "delete":
                deleted.add(nid)
        out = [by[i] for i in order if include_deleted or i not in deleted]
        out.sort(key=lambda n: (n.t, n.written, n.id))
        return out

    def sources(self):
        """Every `source` key ever written (deleted included): markers are
        imported once, and a marker the analyst deleted stays deleted."""
        return {r.get("source") for r in self.lines()
                if r.get("op") == "add" and r.get("source")}


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------
def _wall_of(note, start_epoch):
    if note.wall is not None:
        return float(note.wall)
    if start_epoch is not None:
        return float(start_epoch) + float(note.t)
    return None


def render_md(notes, *, video_name, sha="", duration=0.0, start_epoch=None,
              source_label="", digest="", md_dir=None, carried=()):
    authors = sorted({a for n in notes for a in (n.author or "").split("/")
                      if a})
    out = ["# Notes - %s" % video_name, "",
           "<!-- Generated by ATK Media from its notes journal. Edit notes "
           "in ATK: changes made here are overwritten. -->",
           MD_MARK % (digest or "empty"), "",
           "- File: %s" % video_name]
    if sha:
        out.append("- SHA-256: %s" % sha)
    if duration:
        out.append("- Length: %s" % timefmt.hms2(duration))
    if start_epoch is not None:
        out.append("- Starts: %s (wall clock)" % timefmt.wall(start_epoch))
    if source_label:
        out.append("- Source: %s" % source_label)
    out.append("- Analysts: %s" % (", ".join(authors) or "-"))
    out.append("- Notes: %d" % len(notes))
    out.append("")
    for n in notes:
        pos = timefmt.hms2(n.t)
        if n.t_end is not None and n.t_end > n.t:
            pos += " - " + timefmt.hms2(n.t_end)
        line = "- **%s**" % pos
        if duration and n.t_end is not None and n.t_end > duration + 0.5:
            line += " (runs on into the next file)"
        w = _wall_of(n, start_epoch)
        if w is not None:
            line += " · %s" % timefmt.wall(w)
        if n.tags:
            line += " · " + " ".join("[%s]" % t for t in n.tags)
        if n.text:
            line += " " + " ".join(n.text.split())
        if n.author:
            line += " - %s" % n.author
        out.append(line)
        if n.snapshot:
            out.append("  ![snapshot %s](%s)" % (pos, n.snapshot.replace(
                "\\", "/")))
    if carried:
        out += ["", "Carried in from the file before:"]
        for a, b, text in carried:
            out.append("- **%s - %s** %s" % (timefmt.hms2(a),
                                              timefmt.hms2(b), text))
    return "\n".join(out) + "\n"


def cues(notes, default_s=DEFAULT_CUE_S, duration=0.0, carried=()):
    """[(start, end, text)] -- non-overlapping, time-ordered. Where two
    notes collide the EARLIER cue is cut where the later begins; none is
    ever dropped (identical times get the later one 1 ms on)."""
    items = [[float(a), float(b), "(continued) " + text]
             for a, b, text in carried]
    for n in notes:
        end = n.t_end if (n.t_end is not None and n.t_end > n.t) \
            else n.t + default_s
        text = ((" ".join("[%s]" % t for t in n.tags) + " ")
                if n.tags else "") + " ".join((n.text or "").split())
        text = text.strip() or "(note)"
        if duration and end > duration:
            # a range note that runs on into the next chunk: the cue stops
            # where this file stops, and says so
            end = max(float(n.t) + 0.1, float(duration))
            text += " (continues)"
        items.append([float(n.t), float(end), text])
    items.sort(key=lambda c: c[0])
    for i in range(1, len(items)):
        if items[i][0] <= items[i - 1][0]:
            items[i][0] = items[i - 1][0] + 0.001
            items[i][1] = max(items[i][1], items[i][0] + 0.001)
    for i in range(len(items) - 1):
        if items[i][1] > items[i + 1][0]:
            items[i][1] = items[i + 1][0]
    return [tuple(c) for c in items]


def render_srt(notes, default_s=DEFAULT_CUE_S, duration=0.0, carried=()):
    out = []
    for i, (a, b, text) in enumerate(cues(notes, default_s, duration,
                                          carried), 1):
        out += [str(i), "%s --> %s" % (timefmt.srt_time(a),
                                       timefmt.srt_time(b)), text, ""]
    return "\n".join(out)


_SRT_TIME = re.compile(r"^(\d\d:\d\d:\d\d,\d\d\d) --> (\d\d:\d\d:\d\d,\d\d\d)$")


def parse_srt_strict(text):
    """A strict SRT reader: numbered from 1 in order, valid times, start <
    end, cues non-overlapping and time-ordered. Raises ValueError."""
    if text.startswith("\ufeff"):
        text = text[1:]
    blocks = [b for b in re.split(r"\r?\n\r?\n", text.strip()) if b.strip()]
    out = []
    last_end = -1.0
    for k, b in enumerate(blocks, 1):
        lines = b.splitlines()
        if len(lines) < 3:
            raise ValueError("cue %d has no text" % k)
        if lines[0].strip() != str(k):
            raise ValueError("cue %d is numbered %r" % (k, lines[0]))
        m = _SRT_TIME.match(lines[1].strip())
        if not m:
            raise ValueError("cue %d time line %r" % (k, lines[1]))
        a, b2 = (timefmt.parse_srt_time(m.group(1)),
                 timefmt.parse_srt_time(m.group(2)))
        if not a < b2:
            raise ValueError("cue %d ends before it starts" % k)
        if a < last_end - 1e-9:
            raise ValueError("cue %d overlaps the one before" % k)
        last_end = b2
        out.append((a, b2, "\n".join(lines[2:])))
    return out


def parse_srt_loose(text):
    """Any reasonable SRT (other people's, Whisper's) -> [(start, end, text)]."""
    if text.startswith("\ufeff"):
        text = text[1:]
    out = []
    for b in re.split(r"\r?\n\r?\n", text.strip()):
        lines = [x for x in b.splitlines() if x.strip()]
        for i, ln in enumerate(lines):
            if "-->" in ln:
                try:
                    a, c = [x.strip().split(" ")[0] for x in ln.split("-->")]
                    out.append((timefmt.parse_srt_time(a),
                                timefmt.parse_srt_time(c),
                                " ".join(lines[i + 1:])))
                except ValueError:
                    pass
                break
    return out


class NoteBook:
    """The journal plus its two outputs for one video (a Sidecar)."""

    def __init__(self, sidecar, *, video_name, sha_fn=lambda: "",
                 duration=0.0, start_epoch=None, source_label="",
                 cue_s=DEFAULT_CUE_S):
        self.sc = sidecar
        self.journal = Journal(sidecar.journal)
        self.video_name = video_name
        self.sha_fn = sha_fn
        self.duration = duration
        self.start_epoch = start_epoch
        self.source_label = source_label
        self.cue_s = cue_s
        self.on_change = None        # fn(sidecar) -- the notes index

    def carried(self):
        """Cues carried in from the previous file of a reel (range notes
        that run on into this one), kept in this file's .json sidecar."""
        try:
            return [tuple(c) for c in (self.sc.load_meta().get(
                "carry_cues") or [])]
        except Exception:                                # noqa: BLE001
            return []

    def notes(self):
        return self.journal.notes()

    def regenerate(self):
        notes = self.journal.notes()
        carried = self.carried()
        if not notes and not carried and not self.sc.md.exists() and \
                not self.sc.srt.exists():
            return False                 # nothing to write, nothing to clear
        md = render_md(notes, video_name=self.video_name, sha=self.sha_fn(),
                       duration=self.duration, start_epoch=self.start_epoch,
                       source_label=self.source_label,
                       digest=self.journal.digest(), carried=carried)
        write_atomic(self.sc.md, md)
        write_atomic(self.sc.srt, render_srt(notes, self.cue_s,
                                             self.duration, carried))
        if self.on_change is not None:
            try:
                self.on_change(self.sc)
            except Exception:                            # noqa: BLE001
                log.debug("notes on_change failed", exc_info=True)
        log.debug("notes rewritten: %s (%d notes)", self.sc.md, len(notes))
        return True

    def recover(self):
        """At open: if the .md does not carry the journal's digest (a crash
        between append and rewrite, or a hand edit), rewrite both."""
        dig = self.journal.digest()
        if dig == "empty":
            return False
        try:
            head = self.sc.md.read_text(encoding="utf-8")[:4000]
        except (FileNotFoundError, OSError):
            head = ""
        if (MD_MARK % dig) in head and self.sc.srt.exists():
            return False
        log.info("notes files out of step with the journal -- rewriting %s",
                 self.sc.md)
        self.regenerate()
        return True

    # convenience wrappers that rewrite after every change
    def add(self, *a, **kw):
        nid = self.journal.add(*a, **kw)
        self.regenerate()
        return nid

    def edit(self, *a, **kw):
        r = self.journal.edit(*a, **kw)
        self.regenerate()
        return r

    def delete(self, *a, **kw):
        self.journal.delete(*a, **kw)
        self.regenerate()


def marker_key(rec):
    blob = json.dumps(rec, sort_keys=True)
    return "marker:" + hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def import_markers(book, log_records, video_name, chunk_start=None,
                   author="Wall"):
    """atkwatch markers ("marker" events with file + offset_s) for this
    file -> notes tagged Wall marker. Idempotent (keyed on the log line),
    so it is re-run on every open. -> number added."""
    have = book.journal.sources()
    added = 0
    for rec in log_records or []:
        if rec.get("event") != "marker" or rec.get("file") != video_name:
            continue
        try:
            off = float(rec.get("offset_s"))
        except (TypeError, ValueError):
            continue
        key = marker_key(rec)
        if key in have:
            continue
        wall = (chunk_start + off) if chunk_start is not None else None
        book.journal.add(off, rec.get("note") or "Marked on the Wall",
                         tags=["Wall marker"], author=author, wall=wall,
                         source=key)
        have.add(key)
        added += 1
    if added:
        book.regenerate()
        log.info("imported %d Wall marker(s) into %s", added, video_name)
    return added


WATCH_KIND_WORDS = {"hit": "Watch hit", "motion": "Watch motion",
                    "audio": "Watch audio", "sweep": "Watch sweep",
                    "fault": "Watch fault", "house": "Watch"}


def import_watch(book, entries, chunk_start, duration, author="Watchstander"):
    """atkwatch Watchstander log entries for THIS camera whose wall-clock
    time falls inside this file -> notes tagged 'Watchstander' + the kind.
    Idempotent (keyed on the entry id); a deleted one stays deleted.
    -> number added."""
    if chunk_start is None:
        return 0
    have = book.journal.sources()
    added = 0
    for e in entries or []:
        try:
            ts = float(e.get("ts"))
        except (TypeError, ValueError):
            continue
        off = ts - float(chunk_start)
        if not (0.0 <= off <= float(duration or 0) + 0.5):
            continue
        key = "watch:%s" % (e.get("entry_id") or marker_key(e)[7:])
        if key in have:
            continue
        kind = str(e.get("kind") or "")
        text = " ".join(str(e.get("text") or "").split()) or "Watch entry"
        book.journal.add(off, text, tags=["Watchstander",
                                          WATCH_KIND_WORDS.get(kind, "Watch")],
                         author=author, wall=ts, source=key)
        have.add(key)
        added += 1
    if added:
        book.regenerate()
        log.info("imported %d Watchstander entr%s into %s", added,
                 "y" if added == 1 else "ies", book.video_name)
    return added
