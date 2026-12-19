"""Shared test fixtures: a scratch folder (ATKMEDIA_TEST_DIR, which the
test .bat points at its run folder on D:) and the known-answer clips, made
once per run."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from atkmedia.testing import make_clips

_CLIPS = None


def scratch(name):
    base = os.environ.get("ATKMEDIA_TEST_DIR") or tempfile.gettempdir()
    d = Path(base) / "atkmedia_tests" / name
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    return d


def clips():
    """The synthetic clips (built once per run, ~4 MB)."""
    global _CLIPS
    if _CLIPS is None:
        base = os.environ.get("ATKMEDIA_TEST_DIR") or tempfile.gettempdir()
        d = Path(base) / "atkmedia_clips"
        make_clips.make_all(d, os.environ.get("ATKMEDIA_FFMPEG") or None)
        _CLIPS = d
    return _CLIPS


def have_ffmpeg():
    from atkmedia import ffbin
    return bool(ffbin.ffmpeg_path()) and bool(ffbin.ffprobe_path())
