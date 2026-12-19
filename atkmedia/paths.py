"""Storage rooting for the Media workspace. Bill's hard rule, enforced in code:
atkmedia never writes notes, caches, thumbnails, exports or logs to C:\\ or a
Windows user-profile folder (AppData, Users). Its data root lives on D:\\ beside
the toolkit (default ATK\\data\\atk_media).

Copied from atk_share's paths.py (not imported) and extended with the Media
layout. String-based checks so they are testable on any OS.
"""
from __future__ import annotations

from pathlib import Path

_FORBIDDEN_PREFIXES = (
    "c:\\windows",
    "c:\\users",
    "c:\\programdata",
    "c:\\program files",
)


def _norm(p) -> str:
    return str(p).lower().replace("/", "\\")


def is_system_path(p) -> bool:
    """True if p is a Windows system/profile location data must never touch.
    A POSIX path like /home/bill matches nothing here (test boxes)."""
    s = _norm(p)
    if "appdata" in s:
        return True
    for root in _FORBIDDEN_PREFIXES:
        if s == root or s.startswith(root + "\\"):
            return True
    if s.startswith("c:\\") or s == "c:":
        return True
    return False


def assert_safe_data_root(p) -> Path:
    """Return Path(p), or raise ValueError if it is a forbidden location."""
    if p is None or not str(p).strip():
        raise ValueError("atkmedia needs a data root (none was given)")
    if is_system_path(p):
        raise ValueError(
            "atkmedia refuses to store data under a system/profile path: %s"
            % p)
    return Path(p)


def safe_to_write_beside(folder) -> bool:
    """Whether sidecars may be written beside a video in `folder`. Same rule
    as the data root: never on C:, never in a profile folder -- a video
    sitting on C: gets its notes under the data root instead."""
    return not is_system_path(folder)


class DataPaths:
    """The layout under one safe data root:

        logs/            atkmedia.log (rotating) + jobs/<id>.log per job
        sidecars/aa/<sha256>/   notes and caches for read-only folders
        exports/         exported clips + custody.jsonl
        reports/         generated markdown reports
        sources.json     the folder sources the operator added
        settings.json    Media's own small state (zones, review, presets)
    """

    def __init__(self, data_root):
        self.root = assert_safe_data_root(data_root)

    def _sub(self, name: str, create: bool = True) -> Path:
        p = self.root / name
        if create:
            p.mkdir(parents=True, exist_ok=True)
        return p

    def logs(self, create: bool = True) -> Path:
        return self._sub("logs", create)

    def job_logs(self, create: bool = True) -> Path:
        p = self.logs(create) / "jobs"
        if create:
            p.mkdir(parents=True, exist_ok=True)
        return p

    def sidecars(self, create: bool = True) -> Path:
        return self._sub("sidecars", create)

    def exports(self, create: bool = True) -> Path:
        return self._sub("exports", create)

    def reports(self, create: bool = True) -> Path:
        return self._sub("reports", create)

    def sources_file(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root / "sources.json"

    def state_file(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root / "state.json"
