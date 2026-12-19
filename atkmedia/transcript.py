"""Transcript lane (plan M5): lines already written beside a video --
atkwatch's live captions (<camid>__<stamp>.subtitles.srt, timed from THEIR
OWN stamp, so mapped through the wall clock) and ATK's subtitles.make()
output (<stem>.<lang>.srt + <stem>.transcript.json). Never our own
.notes.srt. The SPEECH lane comes from the transcript's segments (Whisper's
VAD ran inside the transcription), or says it was not run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import timefmt
from .notes import parse_srt_loose


@dataclass
class Line:
    t: float          # seconds into THIS file
    end: float
    text: str
    origin: str       # "captions" | "whisper"
    file: str


def _read(p):
    try:
        return Path(p).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def for_video(video, duration, start_epoch=None, extra_dirs=()):
    """-> (lines, speech_spans [(a, b)] or None when not run)."""
    video = Path(video)
    lines = []
    speech = None
    dirs = [video.parent] + [Path(d) for d in extra_dirs]
    seen = set()
    for d in dirs:
        try:
            names = [p for p in d.iterdir() if p.is_file()]
        except OSError:
            continue
        for p in names:
            n = p.name
            if p in seen or n.endswith(".notes.srt"):
                continue
            seen.add(p)
            if n.startswith(video.stem + ".") and n.endswith(".srt"):
                for a, b, text in parse_srt_loose(_read(p)):
                    lines.append(Line(a, b, text, "whisper", n))
            elif n == video.stem + ".transcript.json":
                try:
                    rec = json.loads(_read(p))
                    segs = rec.get("segments") or []
                    speech = [(float(s.get("start", 0)), float(s.get("end",
                                                                  0)))
                              for s in segs if s.get("end")]
                except (ValueError, TypeError, AttributeError):
                    pass
            elif n.endswith(".subtitles.srt") and start_epoch is not None:
                a = timefmt.atkwatch_name(n.replace(".subtitles.srt", ".mkv"))
                if a is None:
                    continue
                cap0 = a[1]
                for s0, s1, text in parse_srt_loose(_read(p)):
                    w0 = cap0 + s0
                    off = w0 - start_epoch
                    if -0.5 <= off <= (duration or 0) + 0.5:
                        lines.append(Line(off, off + (s1 - s0), text,
                                          "captions", n))
    lines.sort(key=lambda x: x.t)
    if speech is None and any(x.origin == "whisper" for x in lines):
        speech = [(x.t, x.end) for x in lines if x.origin == "whisper"]
    return lines, speech
