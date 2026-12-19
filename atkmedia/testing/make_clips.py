"""Synthetic clips with KNOWN answers (Bill's practice: always test against a
known-good emitter). Built with ffmpeg's lavfi only -- no fonts, no files.

    python -m atkmedia.testing.make_clips OUT_DIR [--ffmpeg PATH]

KNOWN (night.mkv, 60 s, 640x360, 15 fps, mono 16 kHz AAC):
    a dark, noisy, empty scene the whole time (luma ~28, temporal noise);
    a small bright box crosses left->right from BOX_T0 to BOX_T1;
    the whole frame steps brighter at LIGHT_T (and stays brighter);
    1 kHz tone bursts at TONES; true digital silence over SILENCE;
    a 16-bit frame counter burnt into the top-left (white = 1), bit 0 left.
noaudio.mkv   10 s, no audio track at all.
truncated.mkv night.mkv cut to its first ~55 % of bytes.
chunks/cam01__YYYYMMDD_HHMMSS.mkv   CHUNK_S-second chunks of a "camera",
    chunk CHUNK_MISSING deliberately absent, a box crossing CHUNK_EVENT
    seconds into chunk CHUNK_EVENT_IN.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

W, H, FPS, DUR = 384, 216, 15, 60.0
BOX_T0, BOX_T1 = 20.0, 24.0
LIGHT_T = 40.0
TONES = ((10.0, 11.0), (30.0, 30.5))
SILENCE = (45.0, 55.0)
BITS = 16
BIT_PX = 12

CHUNK_S = 20
CHUNK_COUNT = 5
CHUNK_MISSING = 2
CHUNK_EVENT_IN = 3
CHUNK_EVENT = (8.0, 10.0)
CHUNK_START = "20261217_230000"          # local wall clock of chunk 0
CHUNK_CAM = "cam01"


def _ff(ffmpeg):
    return ffmpeg or os.environ.get("ATKMEDIA_FFMPEG") or "ffmpeg"


def counter_filters():
    """drawbox per bit, lit when bit k of the frame number n is 1."""
    out = []
    for k in range(BITS):
        out.append("drawbox=x=%d:y=0:w=%d:h=%d:color=white:t=fill:"
                   "enable='eq(mod(floor(n/%d),2),1)'"
                   % (k * BIT_PX, BIT_PX, BIT_PX, 2 ** k))
    return out


def video_graph(dur, box=(BOX_T0, BOX_T1), light=LIGHT_T, w=W, h=H,
                fps=FPS, counter=True):
    bw = max(8, w // 16)
    parts = ["color=c=0x1c1c1c:s=%dx%d:r=%d:d=%s[bg]" % (w, h, fps, dur)]
    if box is not None:
        parts.append("color=c=0xe0e0e0:s=%dx%d:r=%d:d=%s[box]"
                     % (bw, bw, fps, dur))
    chain = "[bg]"
    if light is not None:
        parts.append("[bg]eq=brightness=0.22:enable='gte(t,%s)'[lit]" % light)
        chain = "[lit]"
    if box is not None:
        t0, t1 = box
        parts.append(
            "%s[box]overlay=eval=frame:x='if(between(t,%s,%s),(t-%s)/%s*(W-w),"
            "-1000)':y=H/2[mv]" % (chain, t0, t1, t0, t1 - t0))
        chain = "[mv]"
    filt = ["noise=alls=14:allf=t"]
    if counter:
        filt += counter_filters()
    filt.append("format=yuv420p")
    parts.append("%s%s[v]" % (chain, ",".join(filt)))
    return ";".join(parts)


def audio_expr(tones=TONES, silence=SILENCE):
    on = "+".join("between(t,%s,%s)" % t for t in tones) or "0"
    sil = "between(t,%s,%s)" % silence if silence else "0"
    return ("if(%s,0.5*sin(2*PI*1000*t),if(%s,0,0.004*(random(0)*2-1)))"
            % (on, sil))


def _run(argv):
    t = time.monotonic()
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: %s" % r.stderr[-800:])
    return time.monotonic() - t


def make_night(out, ffmpeg=None, dur=DUR):
    # lavfi audio is input 0 (filter_complex has no inputs)
    argv = [_ff(ffmpeg), "-hide_banner", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "aevalsrc='%s':s=16000:d=%s" % (
                audio_expr(), dur),
            "-filter_complex", video_graph(dur),
            "-map", "[v]", "-map", "0:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-g", str(FPS * 2),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k",
            "-shortest", str(out)]
    return _run(argv)


def make_noaudio(out, ffmpeg=None, dur=10.0):
    argv = [_ff(ffmpeg), "-hide_banner", "-y", "-loglevel", "error",
            "-filter_complex", video_graph(dur, box=(3.0, 5.0), light=None),
            "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
            "-g", str(FPS * 2), "-an", str(out)]
    return _run(argv)


def make_truncated(src, out, fraction=0.55):
    data = Path(src).read_bytes()
    Path(out).write_bytes(data[: int(len(data) * fraction)])


def chunk_name(i, start=CHUNK_START, cam=CHUNK_CAM, seconds=CHUNK_S):
    t0 = time.mktime(time.strptime(start, "%Y%m%d_%H%M%S"))
    return "%s__%s.mkv" % (cam, time.strftime(
        "%Y%m%d_%H%M%S", time.localtime(t0 + i * seconds)))


def make_chunks(folder, ffmpeg=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(CHUNK_COUNT):
        if i == CHUNK_MISSING:
            continue
        box = CHUNK_EVENT if i == CHUNK_EVENT_IN else None
        out = folder / chunk_name(i)
        argv = [_ff(ffmpeg), "-hide_banner", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "aevalsrc='%s':s=16000:d=%s" % (
                    audio_expr(tones=(), silence=None), CHUNK_S),
                "-filter_complex", video_graph(CHUNK_S, box=box, light=None),
                "-map", "[v]", "-map", "0:a", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "30", "-g", str(FPS * 2), "-c:a", "aac",
                "-shortest", str(out)]
        _run(argv)
        names.append(out.name)
    return names


def make_all(out_dir, ffmpeg=None, force=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    night = out / "night.mkv"
    if force or not night.is_file():
        make_night(night, ffmpeg)
    if force or not (out / "noaudio.mkv").is_file():
        make_noaudio(out / "noaudio.mkv", ffmpeg)
    if force or not (out / "truncated.mkv").is_file():
        make_truncated(night, out / "truncated.mkv")
    if force or not (out / "chunks").is_dir():
        make_chunks(out / "chunks", ffmpeg)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    make_all(a.out, a.ffmpeg or None, a.force)
    print("clips in", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
