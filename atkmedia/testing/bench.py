"""M0 -- measure before building. Runs exactly what the analyser and the
player run, on real or synthetic files, and writes the numbers down.

    python -m atkmedia.testing.bench --ffmpeg PATH --out RUN_DIR FILE [FILE ...]
    python -m atkmedia.testing.bench --sync NIGHT_CLIP --minutes 10 ...

Per file: analysis speed (x real time) at Standard (about 4 a second) and
Fast (keyframes only), CPU and each GPU decode API ffmpeg offers here; seek
time to the first picture for an ffmpeg child restarted at -ss (accurate and
keyframe-only); and, with --sync, the player's audio/picture alignment on the
known-answer night clip (tone onsets vs. the burnt-in frame counter) plus a
real-time paced run of --minutes measuring how far each shown picture is
from the clock.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import statistics
import sys
import time
from pathlib import Path

from .. import decodeargs, ffbin
from ..player.engine import PlayerEngine
from . import make_clips as mc

_PTS = re.compile(r"pts_time:\s*(-?[\d.]+)")


def analysis_speed(path, mode, hw, info, timeout=600):
    pts = []

    def on(line):
        if "showinfo" in line:
            m = _PTS.search(line)
            if m:
                pts.append(float(m.group(1)))
                return True
        return False

    w, h = decodeargs.ANALYSIS_W, decodeargs.ANALYSIS_H
    argv = decodeargs.analysis_argv(ffbin.ffmpeg_path(), path, mode, hw)
    t0 = time.monotonic()
    c = ffbin.Child(argv, on_stderr=on, name="bench")
    n = 0
    refused = False
    try:
        while time.monotonic() - t0 < timeout:
            b = ffbin.read_exact(c.stdout, w * h)
            if not b or len(b) < w * h:
                break
            n += 1
    finally:
        rc = c.wait(5)
        tail = c.tail()
        c.kill()
    dt = time.monotonic() - t0
    low = tail.lower()
    if hw and any(k in low for k in ffbin.HW_REFUSED):
        refused = True
    covered = (pts[-1] - pts[0]) if len(pts) > 1 else 0.0
    dur = info.duration or covered
    return {"mode": mode, "hw": hw or "cpu", "samples": n,
            "wall_s": round(dt, 3), "media_s": round(dur, 2),
            "x_realtime": round(dur / dt, 1) if dt > 0 else 0,
            "samples_per_s": round(n / dur, 2) if dur else 0,
            "exit": rc, "hw_refused": refused, "ffmpeg_said": tail[-300:]}


def seek_times(path, info, hw, n=8, box=(960, 540), fast=False, seed=7):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        t = rnd.uniform(1.0, max(1.5, info.duration - 3.0))
        eng = PlayerEngine(path, info, box=box, hw=hw or "off")
        t0 = time.monotonic()
        eng.open(t, fast=fast, audio=False)
        f = eng.wait_first_frame(10.0)
        dt = time.monotonic() - t0
        eng.close()
        out.append({"t": round(t, 2), "first_picture_ms": round(dt * 1000),
                    "landed_at": round(f.pts, 3) if f else None,
                    "error_s": round(f.pts - t, 3) if f else None})
    ms = [o["first_picture_ms"] for o in out]
    return {"hw": hw or "cpu", "fast": fast, "trials": out,
            "median_ms": statistics.median(ms), "max_ms": max(ms)}


def read_counter(img, bits=mc.BITS, px=mc.BIT_PX, scale=1.0):
    """Frame number from the burnt-in counter (picture at native size)."""
    v = 0
    for k in range(bits):
        x = int((k * px + px / 2) * scale)
        y = int(px / 2 * scale)
        if img[y, x].mean() > 128:
            v |= 1 << k
    return v


def av_alignment(path, info, hw=""):
    """Seek before each known tone; measure where the tone starts in the
    PCM the player hands out and where pictures land against the counter.
    -> lip-sync offsets in ms (audio - picture; 0 = perfect)."""
    import numpy as np
    res = []
    for (t_on, _t_off) in mc.TONES:
        start = t_on - 1.5
        eng = PlayerEngine(path, info, box=(0, 0), hw=hw or "off")
        eng.open(start, audio=True)
        f = eng.wait_first_frame(10.0)
        pcm = bytearray()
        end = time.monotonic() + 10
        while len(pcm) < 48000 * 4 * 3 and time.monotonic() < end:
            pcm += eng.read_audio(65536)
            time.sleep(0.005)
        frames = []
        end = time.monotonic() + 5
        while len(frames) < 10 and time.monotonic() < end:
            fr = eng.take_frame_for(1e9)
            if fr is not None:
                frames.append(fr)
            else:
                time.sleep(0.005)
        eng.close()
        a = np.frombuffer(bytes(pcm[: len(pcm) // 4 * 4]), np.int16)
        a = a.reshape(-1, 2)[:, 0].astype(np.float32) / 32768.0
        win = 480
        onset = None
        for i in range(0, len(a) - win, win // 4):
            if np.sqrt(np.mean(a[i:i + win] ** 2)) > 0.1:
                onset = i
                break
        audio_err = ((start + onset / 48000.0) - t_on) if onset is not None \
            else None
        vid = []
        for fr in frames:
            n = read_counter(fr.array())
            vid.append(fr.pts - n / float(mc.FPS))
        video_err = statistics.median(vid) if vid else None
        res.append({"tone_at": t_on, "seek_to": start,
                    "audio_error_ms": None if audio_err is None
                    else round(audio_err * 1000, 1),
                    "picture_error_ms": None if video_err is None
                    else round(video_err * 1000, 1),
                    "lip_sync_ms": None if None in (audio_err, video_err)
                    else round((audio_err - video_err) * 1000, 1),
                    "first_picture": round(f.pts, 3) if f else None})
    return res


def paced_run(path, info, minutes, hw=""):
    """Play at 1x against a sample-counting audio clock paced by the wall
    clock (a stand-in for the sound card -- the real QAudioSink clock is
    checked on Bill's machine). Records clock - pts for each shown picture."""
    eng = PlayerEngine(path, info, box=(960, 540), hw=hw or "off")
    eng.open(0.0, audio=info.has_audio)
    t0 = time.monotonic()
    played = 0
    errs = []
    stalls = 0
    dur = min(minutes * 60.0, info.duration - 0.5)
    while True:
        el = time.monotonic() - t0
        if el >= dur or eng.ended:
            break
        want = int(el * 48000) * 4
        if info.has_audio and want > played:
            got = eng.read_audio(want - played)
            if len(got) < want - played:
                stalls += 1
            played += len(got)
            clock = played / 192000.0
        else:
            clock = el
        fr = eng.take_frame_for(clock)
        if fr is not None:
            errs.append(clock - fr.pts)
        time.sleep(0.004)
    eng.close()
    errs_ms = sorted(abs(e) * 1000 for e in errs)
    if not errs_ms:
        return {"shown": 0}
    return {"minutes": round(dur / 60, 2), "shown": len(errs_ms),
            "expected": int(dur * (info.fps or 25)),
            "median_ms": round(statistics.median(errs_ms), 1),
            "p99_ms": round(errs_ms[int(len(errs_ms) * 0.99) - 1], 1),
            "max_ms": round(errs_ms[-1], 1), "audio_stalls": stalls}


def sink_clock_run(minutes):
    """The sound card's clock against the wall clock: feed silence to the
    default output through QAudioSink (exactly as the player does) for
    `minutes` and record how far processedUSecs drifts. The player shows
    pictures by that clock, so this drift IS the lip-sync drift on this
    machine. Needs PySide6 and a sound device (ATK's environment on Bill's
    PC); returns {"skipped": why} otherwise."""
    try:
        from PySide6.QtCore import QCoreApplication
        from PySide6.QtMultimedia import (QAudioFormat, QAudioSink,
                                          QMediaDevices)
    except Exception as e:                               # noqa: BLE001
        return {"skipped": "no PySide6 here (%s)" % e}
    app = QCoreApplication.instance() or QCoreApplication([])
    dev = QMediaDevices.defaultAudioOutput()
    if dev.isNull():
        return {"skipped": "no sound output device"}
    fmt = QAudioFormat()
    fmt.setSampleRate(48000)
    fmt.setChannelCount(2)
    fmt.setSampleFormat(QAudioFormat.Int16)
    sink = QAudioSink(dev, fmt)
    sink.setBufferSize(48000)
    sink.setVolume(0.0)
    io = sink.start()
    silence = bytes(48000 * 4 // 10)
    t0 = None
    samples = []
    end = time.monotonic() + minutes * 60.0
    while time.monotonic() < end:
        app.processEvents()
        free = sink.bytesFree()
        if free >= 4096:
            io.write(silence[: free - free % 4])
        p = sink.processedUSecs() / 1e6
        if t0 is None and p > 0:
            t0 = (time.monotonic(), p)
        if t0 is not None:
            samples.append((time.monotonic() - t0[0], p - t0[1]))
        time.sleep(0.01)
    sink.stop()
    if len(samples) < 10:
        return {"skipped": "the sound device did not play"}
    drift = [(p - w) * 1000 for w, p in samples]
    return {"minutes": minutes, "device": dev.description(),
            "drift_end_ms": round(drift[-1], 1),
            "drift_worst_ms": round(max(abs(d) for d in drift), 1),
            "jitter_ms": round(statistics.pstdev(drift), 1)}


def make_bench_set(out_dir, ffmpeg=None):
    """The camera-shaped bench files (made once, kept): 1080p H.264 300 s
    (one atkwatch chunk), 1080p H.265 120 s, and a 10-minute 640x360 clip
    with audio for the paced lip-sync run."""
    import subprocess
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg or ffbin.ffmpeg_path() or "ffmpeg"
    plan = (("h264_1080p_300s.mkv", 300, 1920, 1080,
             ["-c:v", "libx264", "-preset", "ultrafast", "-b:v", "6M",
              "-maxrate", "6M", "-bufsize", "12M", "-g", "30"]),
            ("h265_1080p_120s.mkv", 120, 1920, 1080,
             ["-c:v", "libx265", "-preset", "ultrafast", "-b:v", "3M",
              "-x265-params", "keyint=30:log-level=error"]),
            ("long_600s.mkv", 600, 640, 360,
             ["-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
              "-g", "30"]))
    made = []
    for name, dur, w, h, venc in plan:
        p = out / name
        if not p.is_file():
            g = mc.video_graph(dur, box=(dur / 3.0, dur / 3.0 + 4),
                               light=dur * 2 / 3.0, w=w, h=h, fps=15)
            argv = [ff, "-hide_banner", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "aevalsrc='%s':s=16000:d=%s" % (
                        mc.audio_expr(), dur),
                    "-filter_complex", g, "-map", "[v]", "-map", "0:a"] + \
                venc + ["-c:a", "aac", "-shortest", str(p)]
            r = subprocess.run(argv, capture_output=True, text=True)
            if r.returncode != 0:
                print("could not make %s: %s" % (name, r.stderr[-300:]))
                continue
        made.append(p)
    return made


def newest_recording(root):
    """The newest atkwatch direct chunk under a recordings root, if any."""
    from .. import timefmt
    best = None
    for p in Path(root).rglob("*.mkv"):
        a = timefmt.atkwatch_name(p.name)
        if a and not a[2] and (best is None or a[1] > best[0]):
            best = (a[1], p)
    return best[1] if best else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="atkmedia M0 bench")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--sync", default="", help="the known-answer night clip "
                    "('auto' makes it)")
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--no-hw", action="store_true")
    ap.add_argument("--make", default="", help="make the bench files here "
                    "(kept between runs) and bench them")
    ap.add_argument("--real-from", default="", help="also bench the newest "
                    "atkwatch chunk under this recordings folder")
    ap.add_argument("--sink-minutes", type=float, default=0.0,
                    help="also measure the sound card clock for this long")
    ap.add_argument("--paced", default="", help="a file for the paced 1x "
                    "run (default: the made long_600s.mkv)")
    a = ap.parse_args(argv)
    if a.ffmpeg:
        ffbin.configure(a.ffmpeg)
    report = {"when": time.strftime("%Y-%m-%d %H:%M:%S"),
              "machine": platform.platform(), "cpu": platform.processor(),
              "cores": os.cpu_count(), "ffmpeg": ffbin.ffmpeg_path(),
              "ffmpeg_major": ffbin.ff_major(), "files": [], "sync": None}
    hws = [""] + ([] if a.no_hw else list(ffbin.hw_modes()))
    files = list(a.files)
    paced = a.paced
    if a.make:
        made = make_bench_set(a.make)
        files += [str(p) for p in made if "1080p" in p.name]
        if not paced:
            paced = next((str(p) for p in made if "long" in p.name), "")
    if a.real_from and Path(a.real_from).is_dir():
        r = newest_recording(a.real_from)
        if r is not None:
            files.insert(0, str(r))
            report["real_chunk"] = str(r)
    for f in files:
        info = ffbin.probe(f)
        entry = {"file": os.path.basename(f), "codec": info.vcodec,
                 "size": "%dx%d" % (info.width, info.height),
                 "fps": round(info.fps, 3), "duration": info.duration,
                 "bytes": os.path.getsize(f), "analysis": [], "seek": []}
        for hw in hws:
            for mode in ("standard", "fast"):
                r = analysis_speed(f, mode, hw, info)
                entry["analysis"].append(r)
                print(json.dumps(r), flush=True)
            for fast in (False, True):
                s = seek_times(f, info, hw, n=6, fast=fast)
                entry["seek"].append({k: v for k, v in s.items()
                                      if k != "trials"} | {
                    "worst_error_s": max(abs(t["error_s"] or 0)
                                         for t in s["trials"])})
                print(json.dumps(entry["seek"][-1]), flush=True)
        report["files"].append(entry)
    if a.sync == "auto":
        base = os.environ.get("ATKMEDIA_TEST_DIR") or a.out or "."
        a.sync = str(mc.make_all(Path(base) / "clips") / "night.mkv")
    if a.sync:
        info = ffbin.probe(a.sync)
        pfile = paced or a.sync
        pinfo = ffbin.probe(pfile)
        report["sync"] = {"alignment": av_alignment(a.sync, info),
                          "paced_file": os.path.basename(pfile),
                          "paced": paced_run(pfile, pinfo, a.minutes)}
        p = report["sync"]["paced"]
        lips = [abs(x["lip_sync_ms"]) for x in report["sync"]["alignment"]
                if x["lip_sync_ms"] is not None]
        seeks = [s_["max_ms"] for f_ in report["files"] for s_ in f_["seek"]
                 if s_["fast"]]
        report["targets"] = {
            "first_picture_after_seek_under_300ms": bool(seeks) and
            max(seeks) < 300,
            "lip_sync_within_80ms": bool(lips) and max(lips) <= 80 and
            p.get("p99_ms", 1e9) <= 80}
        print(json.dumps(report["sync"]), flush=True)
        print("TARGETS:", json.dumps(report["targets"]), flush=True)
    if a.sink_minutes > 0:
        report["sound_card"] = sink_clock_run(a.sink_minutes)
        print("SOUND CARD:", json.dumps(report["sound_card"]), flush=True)
        sc = report["sound_card"]
        if "drift_worst_ms" in sc and "targets" in report:
            report["targets"]["sound_card_drift_within_80ms"] = \
                sc["drift_worst_ms"] <= 80
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "m0_bench.json").write_text(json.dumps(report, indent=2),
                                           encoding="utf-8")
        print("written", out / "m0_bench.json")
    missed = [k for k, v in (report.get("targets") or {}).items() if not v]
    if missed:
        print("TARGETS MISSED: %s -- per the build plan this goes to Bill "
              "before any change of player engine." % ", ".join(missed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
