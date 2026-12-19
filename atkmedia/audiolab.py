"""What Media keeps, per video, of the Forensics audio work done for it.

Restore Audio (with its faint-sounds detector), HARK and Voice Print run in
the Digital Forensics Workshop engine, inside Media's own Forensics case
(the host does that: this package never imports the engine). What comes
back is summarised here, beside the video, so the timeline can draw it
without opening the case:

    <video>.audio.json
        case_root, case_id         where the runs are (the case is the truth)
        input                      the audio stream copy inside the case
        audio_offset               seconds: audio stream start - container
                                   start (DFW times + this = file position)
        restore                    {run_id, best, measured_best, issues,
                                    results:[{option, files, error}]}
        faint                      [{start_s, end_s, snr_db, lo_hz, hi_hz}]
        hark                       {id, budget, sentence,
                                    segments:[{start_s, end_s, status,
                                               f0_median_hz, track,
                                               machine}]}
        voiceprint                 {run_id, matches:[...], segments:[...]}
                                   LEADS ONLY - never an identification

Standard library only. Worker threads write; the GUI reads.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from . import ffbin
from .logging_setup import get_logger
from .sidecar import read_json, write_atomic

log = get_logger("audiolab")

LEADS_WORDS = ("Voice Print scores are LEADS, not identifications: a "
               "similar voice is a reason to look, never a finding by "
               "itself. Calibration, recording quality, language and "
               "channel all move the score.")


def load(sidecar):
    if sidecar is None:
        return {}
    return read_json(Path(sidecar.audio), {}) or {}


def update(sidecar, **kw):
    d = load(sidecar)
    d.update(kw)
    d["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_atomic(Path(sidecar.audio), json.dumps(d, indent=1,
                                                 sort_keys=True))
    return d


def audio_offset(path, timeout=30.0):
    """(audio stream start - container start) in seconds; 0.0 when ffprobe
    cannot say. ffprobe runs as a child, as always."""
    argv = [ffbin.ffprobe_path(), "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=start_time:format=start_time", "-of",
            "json", str(path)]
    try:
        out = subprocess.run(argv, capture_output=True, timeout=timeout,
                             creationflags=getattr(subprocess,
                                                   "CREATE_NO_WINDOW", 0))
        d = json.loads(out.stdout.decode("utf-8", "replace") or "{}")
        a = float(((d.get("streams") or [{}])[0]).get("start_time") or 0.0)
        f = float((d.get("format") or {}).get("start_time") or 0.0)
        return round(a - f, 4)
    except (OSError, ValueError, subprocess.SubprocessError, IndexError):
        log.debug("audio offset unknown for %s", path, exc_info=True)
        return 0.0


def take_audio_argv(src, dest):
    """Stream copy of the first audio stream: bit-for-bit the recorded
    audio, no re-encode. The video is only read."""
    return [ffbin.ffmpeg_path(), "-hide_banner", "-nostdin", "-loglevel",
            "error", "-i", str(src), "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-c", "copy", "-f", "matroska", str(dest)]


def faint_from(analysis):
    """restore's analysis dict -> the faint events Media draws."""
    fa = (analysis or {}).get("faint") or {}
    out = []
    for e in fa.get("events") or []:
        if not e.get("faint"):
            continue
        try:
            out.append({"start_s": float(e["start_s"]),
                        "end_s": float(e["end_s"]),
                        "snr_db": e.get("broadband_snr_db"),
                        "lo_hz": e.get("f_lo"),
                        "hi_hz": e.get("f_hi")})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _ev(a, b, kind, peak, label, offset):
    from .events import Event
    return Event(float(a) + offset, float(b) + offset, kind, float(peak),
                 (float(a) + float(b)) / 2 + offset, label=label)


def faint_events(d, offset=0.0):
    off = offset + float(d.get("audio_offset") or 0.0)
    return [_ev(f["start_s"], f["end_s"], "faint",
                f.get("snr_db") or 0.0, "faint sound", off)
            for f in d.get("faint") or []]


def voice_events(d, offset=0.0, include_possible=True, include_machines=False):
    """HARK segments -> Event kind "voice" (label detected / possible)."""
    off = offset + float(d.get("audio_offset") or 0.0)
    out = []
    for g in ((d.get("hark") or {}).get("segments") or []):
        st = g.get("status", "")
        if st not in ("detected", "possible"):
            continue
        if st == "possible" and not include_possible:
            continue
        if g.get("machine") and not include_machines:
            continue
        lab = st + (" - machine" if g.get("machine") else "")
        if g.get("f0_median_hz"):
            lab += " - pitch ~%.0f Hz" % float(g["f0_median_hz"])
        out.append(_ev(g["start_s"], g["end_s"], "voice",
                       g.get("f0_median_hz") or 0.0, lab, off))
    out.sort(key=lambda e: e.start)
    return out


def vprint_events(d, offset=0.0):
    """Voice Print segments -> Event kind "vprint", label = closest profile
    (a lead)."""
    off = offset + float(d.get("audio_offset") or 0.0)
    vp = d.get("voiceprint") or {}
    out = []
    for g in vp.get("segments") or []:
        try:
            out.append(_ev(g["start"], g["end"], "vprint",
                           g.get("best_score") or 0.0,
                           "closest profile: %s (lead)" % (
                               g.get("best_name") or g.get("best") or "?"),
                           off))
        except (KeyError, TypeError, ValueError):
            continue
    return out
