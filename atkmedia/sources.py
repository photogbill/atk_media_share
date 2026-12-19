"""Sources -- the top level of the Media library (D1, D2).

Three families, never mixed:
  cameras  atkwatch's recordings root (site -> camera -> day). Found from the
           root the host passes in; the engine never imports atkwatch.
  storage  atk_share's evidence root (host -> folders), released files only.
  folder   each folder the operator adds is its own source, shown by its own
           path. Saved in <data root>/sources.json.

Removing a source never deletes anything -- not a video, not a sidecar.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .logging_setup import get_logger
from .sidecar import write_atomic

log = get_logger("sources")

KINDS = ("cameras", "storage", "folder")
FAMILY_LABEL = {"cameras": "Cameras", "storage": "Storage",
                "folder": "Folders"}


@dataclass
class Source:
    kind: str                 # cameras | storage | folder
    id: str
    label: str
    root: str
    auto: bool = False        # discovered (cameras/storage/library), not added
    analyse_new: bool = False # Analyse new files automatically (off default)
    added: str = ""
    extra: dict = field(default_factory=dict)

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, d):
        d = dict(d or {})
        return cls(kind=str(d.get("kind") or "folder"),
                   id=str(d.get("id") or ""), label=str(d.get("label") or ""),
                   root=str(d.get("root") or ""), auto=bool(d.get("auto")),
                   analyse_new=bool(d.get("analyse_new")),
                   added=str(d.get("added") or ""),
                   extra=dict(d.get("extra") or {}))

    @property
    def path(self):
        return Path(self.root)


def source_id(kind, root):
    norm = str(Path(root)).replace("\\", "/").rstrip("/").lower()
    return "%s:%s" % (kind, hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12])


class SourceBook:
    """The saved folder sources + the auto-discovered ones the host hands in.
    Thread-safe; saves on every change."""

    def __init__(self, data_paths):
        self.paths = data_paths
        self._lock = threading.Lock()
        self._folders = []
        self._auto = []
        self._flags = {}           # id -> {"analyse_new": bool} for auto ones
        self.load()

    # -- persistence --------------------------------------------------------
    def load(self):
        p = self.paths.sources_file()
        data = {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError):
            log.warning("sources.json unreadable; starting empty",
                        exc_info=True)
        with self._lock:
            self._folders = [Source.from_json(d) for d in
                             data.get("folders", []) if d.get("root")]
            self._flags = dict(data.get("flags") or {})
        log.info("sources: %d folder source(s) loaded", len(self._folders))

    def save(self):
        with self._lock:
            data = {"version": 1,
                    "folders": [s.to_json() for s in self._folders],
                    "flags": self._flags}
        write_atomic(self.paths.sources_file(), json.dumps(data, indent=1))

    # -- discovery from the host ---------------------------------------------
    def set_discovered(self, cameras_root=None, storage_root=None,
                       library_dir=None, exports_dir=None):
        """The host passes whatever roots exist; a missing module is just a
        missing source."""
        auto = []
        if cameras_root:
            auto.append(Source("cameras", source_id("cameras", cameras_root),
                               "Camera recordings", str(cameras_root),
                               auto=True))
        if storage_root:
            auto.append(Source("storage", source_id("storage", storage_root),
                               "Storage downloads", str(storage_root),
                               auto=True))
        if library_dir:
            s = Source("folder", source_id("folder", library_dir),
                       "Downloader library", str(library_dir), auto=True,
                       extra={"library": True})
            auto.append(s)
        if exports_dir:
            auto.append(Source("folder", source_id("folder", exports_dir),
                               "Media exports (clips, enhanced copies)",
                               str(exports_dir), auto=True,
                               extra={"exports": True}))
        with self._lock:
            for s in auto:
                s.analyse_new = bool(self._flags.get(s.id, {})
                                     .get("analyse_new", False))
            self._auto = auto
        log.info("sources discovered: %s", ", ".join(
            "%s=%s" % (s.kind, s.root) for s in auto) or "none")

    # -- reading ------------------------------------------------------------
    def all(self):
        with self._lock:
            ids = {s.id for s in self._auto}
            return list(self._auto) + [s for s in self._folders
                                       if s.id not in ids]

    def by_kind(self, kind):
        return [s for s in self.all() if s.kind == kind]

    def get(self, sid):
        return next((s for s in self.all() if s.id == sid), None)

    # -- changing -----------------------------------------------------------
    def add_folder(self, root, label=""):
        root = str(Path(root))
        sid = source_id("folder", root)
        with self._lock:
            for s in self._folders + self._auto:
                if s.id == sid:
                    return s
            s = Source("folder", sid, label or root, root,
                       added=time.strftime("%Y-%m-%d %H:%M:%S"))
            self._folders.append(s)
        self.save()
        log.info("folder source added: %s", root)
        return s

    def remove(self, sid):
        """Forget a folder source. Deletes NOTHING on disk."""
        with self._lock:
            before = len(self._folders)
            self._folders = [s for s in self._folders if s.id != sid]
            gone = before != len(self._folders)
        if gone:
            self.save()
            log.info("folder source removed (nothing deleted): %s", sid)
        return gone

    def set_analyse_new(self, sid, on):
        with self._lock:
            for s in self._folders + self._auto:
                if s.id == sid:
                    s.analyse_new = bool(on)
            self._flags.setdefault(sid, {})["analyse_new"] = bool(on)
        self.save()
