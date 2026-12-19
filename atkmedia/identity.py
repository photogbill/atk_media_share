"""Which file is this? Quick identity (size + mtime) at once; SHA-256 in the
background at first open. A file that already has notes and whose hash has
changed gets a VISIBLE warning and is never silently re-keyed."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from .logging_setup import get_logger

log = get_logger("identity")


@dataclass
class Quick:
    size: int
    mtime_ns: int

    def to_json(self):
        return {"size": self.size, "mtime_ns": self.mtime_ns}

    @classmethod
    def of(cls, path):
        st = os.stat(path)
        return cls(int(st.st_size), int(st.st_mtime_ns))

    @classmethod
    def from_json(cls, d):
        d = d or {}
        return cls(int(d.get("size") or 0), int(d.get("mtime_ns") or 0))


def sha256_of(path, chunk=4 << 20, stop=None, progress=None) -> str:
    """Hash in a worker thread (never the GUI thread). The file is opened
    read-only. `stop()` -> True aborts (returns '')."""
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as fh:
        while True:
            if stop is not None and stop():
                return ""
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
            total += len(b)
            if progress is not None:
                try:
                    progress(total)
                except Exception:                        # noqa: BLE001
                    pass
    return h.hexdigest()


def compare(stored, quick_now, sha_now=""):
    """-> 'same' | 'touched' (size/mtime moved, content unknown yet) |
    'changed' (hash differs) | 'new' (nothing stored)."""
    if not stored:
        return "new"
    sq = Quick.from_json(stored.get("quick"))
    if sha_now and stored.get("sha256"):
        return "same" if sha_now == stored["sha256"] else "changed"
    if sq.size == quick_now.size and sq.mtime_ns == quick_now.mtime_ns:
        return "same"
    return "touched"
