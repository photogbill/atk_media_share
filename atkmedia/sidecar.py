"""Where a video's notes and analysis live (plan §2a, D7, D8).

Beside the video, when its folder is writable and not on C::

    video.mkv                         untouched, opened read-only
    video.notes.md                    the notes, for reading     (generated)
    video.notes.srt                   the notes, as subtitles    (generated)
    .atkmedia/video.mkv.json          identity, probe, review state
    .atkmedia/video.mkv.notes.jsonl   the notes journal (truth, append-only)
    .atkmedia/video.mkv.activity      the movement cache
    .atkmedia/video.mkv.sound         the sound cache
    .atkmedia/video.mkv.thumbs/       event thumbnails, snapshots

Otherwise everything (the .md and .srt included) goes under
<data root>/sidecars/<sha256[:2]>/<sha256>/ -- keyed by content, so a
read-only share's file keeps its notes wherever it is opened from.

Nothing in here ever opens a video for writing, renames it, or touches it.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

from .logging_setup import get_logger
from .paths import safe_to_write_beside

log = get_logger("sidecar")

HIDDEN = ".atkmedia"
#: suffixes of files WE write; the library never lists them as videos
OUR_SUFFIXES = (".notes.md", ".notes.srt", ".notes.jsonl", ".activity",
                ".sound", ".atkmedia.json", ".faces.jsonl")


def write_atomic(path, data, encoding="utf-8"):
    """Write to a temp file in the same folder, then rename over the target
    (a crash leaves the old file or the new one, never half of one)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode(encoding)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".part",
                               dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, str(path))
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default
    except (OSError, ValueError):
        log.warning("unreadable json %s", path, exc_info=True)
        return default


_WRITABLE = {}
_WLOCK = threading.Lock()


def folder_writable(folder) -> bool:
    """Can sidecars go beside videos in `folder`? Tries (once per folder per
    run) to create .atkmedia and a probe file in it. Never on C:."""
    folder = Path(folder)
    key = str(folder).lower()
    with _WLOCK:
        if key in _WRITABLE:
            return _WRITABLE[key]
    ok = False
    if safe_to_write_beside(folder) and os.access(str(folder), os.W_OK):
        try:
            d = folder / HIDDEN
            d.mkdir(exist_ok=True)
            probe = d / (".probe_%d" % os.getpid())
            probe.write_bytes(b"ok")
            try:
                probe.unlink()
            except OSError:
                pass                # cannot delete is fine; we could write
            ok = True
        except OSError:
            ok = False
    with _WLOCK:
        _WRITABLE[key] = ok
    log.debug("folder %s writable for sidecars: %s", folder, ok)
    return ok


def forget_writable_cache():
    with _WLOCK:
        _WRITABLE.clear()


class Sidecar:
    """The file names for one video. Construct with SidecarStore.locate()."""

    def __init__(self, video, beside, base, visible):
        self.video = Path(video)
        self.beside = bool(beside)
        self.base = Path(base)            # where the hidden files go
        self.visible = Path(visible)      # where .notes.md / .srt go
        n = self.video.name
        self.meta = self.base / (n + ".json")
        self.journal = self.base / (n + ".notes.jsonl")
        self.activity = self.base / (n + ".activity")
        self.sound = self.base / (n + ".sound")
        self.thumbs = self.base / (n + ".thumbs")
        # faces (grouping only), and the audio lab's summary of the
        # Forensics runs (restore / faint sounds / HARK / Voice Print)
        self.faces = self.base / (n + ".faces.jsonl")
        self.facegroups = self.base / (n + ".facegroups.json")
        self.audio = self.base / (n + ".audio.json")
        stem = self.video.stem
        self.md = self.visible / (stem + ".notes.md")
        self.srt = self.visible / (stem + ".notes.srt")

    @property
    def where_words(self):
        return ("beside the video" if self.beside else
                "in ATK's data folder (this folder is read-only)")

    def load_meta(self):
        return read_json(self.meta, {}) or {}

    def save_meta(self, meta):
        meta = dict(meta or {})
        meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_atomic(self.meta, json.dumps(meta, indent=1, sort_keys=True))

    def update_meta(self, **kw):
        m = self.load_meta()
        m.update(kw)
        self.save_meta(m)
        return m

    def thumbs_dir(self):
        self.thumbs.mkdir(parents=True, exist_ok=True)
        return self.thumbs

    def files(self):
        """Every sidecar file that exists (for the Open folder button and
        the disk report)."""
        out = [p for p in (self.md, self.srt, self.meta, self.journal,
                           self.activity, self.sound, self.faces,
                           self.facegroups, self.audio) if p.exists()]
        if self.thumbs.is_dir():
            out += [p for p in self.thumbs.iterdir() if p.is_file()]
        return out

    def disk_bytes(self):
        tot = 0
        for p in self.files():
            try:
                tot += p.stat().st_size
            except OSError:
                pass
        return tot


class SidecarStore:
    def __init__(self, data_paths):
        self.paths = data_paths

    def data_dir_for(self, sha):
        return self.paths.sidecars() / sha[:2] / sha

    def locate(self, video, sha=""):
        """The Sidecar for `video`. Beside it when the folder is writable;
        otherwise keyed by SHA-256 (required then -- None if not known
        yet: the caller hashes first)."""
        video = Path(video)
        if folder_writable(video.parent):
            base = video.parent / HIDDEN
            return Sidecar(video, True, base, video.parent)
        if not sha:
            return None
        d = self.data_dir_for(sha)
        d.mkdir(parents=True, exist_ok=True)
        return Sidecar(video, False, d, d)

    def known_without_hash(self, video):
        """True when locate() needs no hash (writable folder)."""
        return folder_writable(Path(video).parent)


def is_our_file(name) -> bool:
    low = name.lower()
    return any(low.endswith(s) for s in OUR_SUFFIXES) or low == HIDDEN
