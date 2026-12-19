"""The library: lazy, one folder level at a time, in a worker thread (rule 1:
the GUI thread never scans a folder). Never follows a link out of its
source. Recognises video by extension and confirms with ffprobe on first
open; .dav and other DVR oddities are listed as "not playable" with the
reason rather than hidden. A file still growing (size or mtime changed in the
last segment_seconds + 30 s) is shown as STILL RECORDING and not analysed.

Media does not read the Quarantine: .atkq names and quarantine folders are
skipped, so a download appears here only after it is released.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .logging_setup import get_logger
from .sidecar import HIDDEN, is_our_file

log = get_logger("library")

DEFAULT_EXTS = ("mkv", "mp4", "mov", "avi", "ts", "m2ts", "webm", "wmv",
                "flv", "3gp", "mpg", "mpeg", "asf", "dav")
#: known to exist but ffmpeg cannot open them without the vendor's tools
NOT_PLAYABLE = {"dav": "a DVR .dav file (Dahua) -- ffmpeg usually cannot "
                       "read these; export from the DVR as .mp4/.avi"}
SKIP_DIRS = {HIDDEN.lower(), "quarantine", "$recycle.bin",
             "system volume information"}


@dataclass
class Entry:
    """One row the library returns: a folder or a video file."""
    kind: str               # 'dir' | 'video'
    name: str
    path: str
    size: int = 0
    mtime: float = 0.0
    still_recording: bool = False
    playable: bool = True
    reason: str = ""
    extra: dict = field(default_factory=dict)


def _inside(child, root) -> bool:
    try:
        Path(os.path.realpath(child)).relative_to(os.path.realpath(root))
        return True
    except ValueError:
        return False


def _is_link(p: Path) -> bool:
    try:
        if p.is_symlink():
            return True
        # Windows junctions: is_junction exists from 3.12
        isj = getattr(p, "is_junction", None)
        return bool(isj and isj())
    except OSError:
        return True


def is_video_name(name, exts=DEFAULT_EXTS) -> bool:
    low = name.lower()
    if low.endswith(".atkq") or is_our_file(low) or low.startswith(".tmp_"):
        return False
    ext = low.rsplit(".", 1)[-1] if "." in low else ""
    return ext in exts


def list_dir(folder, source_root, exts=DEFAULT_EXTS, growing_s=330.0,
             now=None):
    """-> (dirs, videos) as Entry lists, sorted. Call from a worker thread.
    Links (symlinks, junctions) are not followed; anything resolving outside
    `source_root` is dropped."""
    folder = Path(folder)
    now = time.time() if now is None else now
    dirs, vids = [], []
    try:
        it = list(os.scandir(folder))
    except OSError as e:
        log.warning("cannot list %s: %s", folder, e)
        return [], []
    for de in it:
        name = de.name
        p = Path(de.path)
        try:
            if de.is_symlink() or _is_link(p):
                log.debug("skipping link %s", p)
                continue
            if de.is_dir(follow_symlinks=False):
                if name.lower() in SKIP_DIRS or name.startswith("."):
                    continue
                if not _inside(p, source_root):
                    continue
                dirs.append(Entry("dir", name, str(p)))
            elif de.is_file(follow_symlinks=False) and is_video_name(name,
                                                                     exts):
                st = de.stat(follow_symlinks=False)
                ext = name.lower().rsplit(".", 1)[-1]
                e = Entry("video", name, str(p), int(st.st_size),
                          float(st.st_mtime))
                e.still_recording = (now - e.mtime) < growing_s
                if ext in NOT_PLAYABLE:
                    e.playable, e.reason = False, NOT_PLAYABLE[ext]
                vids.append(e)
        except OSError:
            continue
    dirs.sort(key=lambda e: e.name.lower())
    vids.sort(key=lambda e: e.name.lower())
    return dirs, vids


def walk_videos(root, exts=DEFAULT_EXTS, limit=200000, stop=None):
    """Every video under `root` (worker thread; for 'Analyse this source'
    and the overnight queue). Same link and skip rules as list_dir."""
    out = []
    stack = [Path(root)]
    while stack and len(out) < limit:
        if stop is not None and stop():
            break
        d = stack.pop()
        dirs, vids = list_dir(d, root, exts)
        out.extend(vids)
        stack.extend(Path(x.path) for x in reversed(dirs))
    return out
