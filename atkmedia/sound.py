"""Sound (plan M5): mono 16 kHz PCM from an ffmpeg child, reduced to ten
values a second -- RMS and peak level in dBFS (the SOUND lane) and a 64-band
log spectrogram strip (uint8, shown when the lane is expanded).

Sound events are found at draw time: level above the file's OWN running
floor by N dB. Digital silence (true zeros) tells nothing about the floor and
is left out of it -- so the end of a silent stretch is not an "event".
A file with no audio track is labelled "no audio", never drawn as silence.
"""
from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass

import numpy as np

from . import cachefile, decodeargs, ffbin
from .logging_setup import get_logger

log = get_logger("sound")

RATE = 16000
HOP = RATE // 10                 # 10 values a second
NFFT = 1024
BANDS = 64
FLOOR_DB = -120.0
SILENT_DB = -100.0               # below this a sample is "digital silence"
BLOCK = 600                      # one minute
VERSION = 1


def _band_edges():
    f = np.fft.rfftfreq(NFFT, 1.0 / RATE)
    edges = np.geomspace(50.0, RATE / 2.0, BANDS + 1)
    idx = np.searchsorted(f, edges)
    idx = np.clip(idx, 1, len(f) - 1)
    for i in range(1, len(idx)):
        if idx[i] <= idx[i - 1]:
            idx[i] = min(len(f) - 1, idx[i - 1] + 1)
    return idx


_EDGES = _band_edges()
_WIN = np.hanning(NFFT).astype(np.float32)


def reduce(pcm_f32):
    """Float PCM (n,) at 16 kHz -> (rms_db, peak_db, spec_u8 (m,64)) at
    10 values a second (whole hops only)."""
    x = np.asarray(pcm_f32, np.float32)
    m = len(x) // HOP
    if m == 0:
        return (np.zeros(0, np.float32),) * 2 + (np.zeros((0, BANDS),
                                                          np.uint8),)
    h = x[: m * HOP].reshape(m, HOP)
    rms = np.sqrt(np.mean(h * h, 1))
    peak = np.abs(h).max(1)
    with np.errstate(divide="ignore"):
        rms_db = np.maximum(20 * np.log10(rms), FLOOR_DB).astype(np.float32)
        peak_db = np.maximum(20 * np.log10(peak), FLOOR_DB).astype(np.float32)
    pad = np.concatenate([np.zeros(NFFT // 2, np.float32), x,
                          np.zeros(NFFT, np.float32)])
    frames = np.stack([pad[i * HOP: i * HOP + NFFT] for i in range(m)])
    spec = np.abs(np.fft.rfft(frames * _WIN, axis=1)) / (NFFT / 4)
    e = _EDGES
    bands = np.stack([spec[:, e[i]:e[i + 1]].mean(1) for i in range(BANDS)],
                     1)
    with np.errstate(divide="ignore"):
        bdb = 20 * np.log10(np.maximum(bands, 1e-6))
    spec_u8 = np.clip((bdb + 100.0) * 2.55, 0, 255).astype(np.uint8)
    return rms_db, peak_db, spec_u8


def _block(t, rms, peak, spec):
    n = len(t)
    return (struct.pack("<i", n) + np.asarray(t, np.float64).tobytes() +
            np.asarray(rms, np.float32).tobytes() +
            np.asarray(peak, np.float32).tobytes() +
            np.asarray(spec, np.uint8).tobytes())


def _parse(b):
    n = struct.unpack_from("<i", b, 0)[0]
    o = 4
    t = np.frombuffer(b, np.float64, n, o)
    o += 8 * n
    r = np.frombuffer(b, np.float32, n, o)
    o += 4 * n
    p = np.frombuffer(b, np.float32, n, o)
    o += 4 * n
    s = np.frombuffer(b, np.uint8, n * BANDS, o).reshape(n, BANDS)
    return t, r, p, s


@dataclass
class Sound:
    header: dict
    footer: dict
    t: np.ndarray
    rms: np.ndarray
    peak: np.ndarray
    spec: np.ndarray
    complete: bool

    @property
    def has_audio(self):
        return bool(self.header.get("has_audio", True))

    def floor(self, window_s=30.0):
        """The file's own running floor (10th percentile over ~30 s blocks,
        digital silence left out), interpolated per sample."""
        n = len(self.rms)
        if n == 0:
            return np.zeros(0, np.float32)
        w = max(10, int(window_s * 10))
        centres, vals = [], []
        for a in range(0, n, w // 2):
            seg = self.rms[a:a + w]
            live = seg[seg > SILENT_DB]
            if len(live) >= max(5, len(seg) // 10):
                centres.append(a + len(seg) / 2.0)
                vals.append(float(np.percentile(live, 10)))
        if not centres:
            return np.full(n, SILENT_DB, np.float32)
        return np.interp(np.arange(n), centres, vals).astype(np.float32)


def load(path):
    header, blocks, footer = cachefile.read(path)
    parts = [_parse(b) for b in blocks]
    if parts:
        t = np.concatenate([p[0] for p in parts])
        r = np.concatenate([p[1] for p in parts])
        pk = np.concatenate([p[2] for p in parts])
        s = np.concatenate([p[3] for p in parts])
    else:
        t = r = pk = np.zeros(0, np.float32)
        s = np.zeros((0, BANDS), np.uint8)
    return Sound(header, footer or {}, t, r, pk, s, footer is not None)


def find_events(snd, over_db=12.0, min_dur=0.1, merge_gap=1.0):
    """Sound events: RMS above the running floor by over_db."""
    from .events import Event
    if not snd.has_audio or len(snd.t) == 0:
        return []
    fl = snd.floor()
    excess = snd.rms - fl
    on = (excess >= over_db) & (snd.rms > SILENT_DB)
    out = []
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1):
        k = int(excess[a:b + 1].argmax()) + a
        ev = Event(float(snd.t[a]), float(snd.t[b]) + 0.1, "sound",
                   float(excess[k]), float(snd.t[k]))
        if out and ev.start - out[-1].end <= merge_gap:
            out[-1].end = ev.end
            if ev.peak > out[-1].peak:
                out[-1].peak, out[-1].peak_t = ev.peak, ev.peak_t
        else:
            out.append(ev)
    return [e for e in out if e.end - e.start >= min_dur - 1e-9]


def run(path, out_path, *, info=None, stop=None, progress=None,
        identity=None, priority=0):
    """Analyse the audio of `path` into a sound cache. A file with no audio
    track gets a cache that SAYS so (has_audio false) -- never silence."""
    path = str(path)
    part = str(out_path) + ".part"
    has_audio = bool(getattr(info, "has_audio", True))
    start = 0.0       # positions in the file start at 0 (container start
    #                   time is taken off everywhere in Media)
    header = {"version": VERSION, "kind": "sound", "file":
              os.path.basename(path), "rate": RATE, "hop": HOP,
              "bands": BANDS, "has_audio": has_audio,
              "created": time.strftime("%Y-%m-%d %H:%M:%S"),
              "identity": identity or {}, "start": start}
    wr = cachefile.Writer(part, header)
    t0 = time.monotonic()
    if not has_audio:
        wr.end({"samples": 0, "has_audio": False})
        os.replace(part, str(out_path))
        log.info("sound: %s has no audio track", os.path.basename(path))
        return {"samples": 0, "has_audio": False}
    child = ffbin.Child(decodeargs.pcm_argv(ffbin.ffmpeg_path(), path, RATE),
                        name="sound", priority=priority)
    buf = np.zeros(0, np.float32)
    n_out = 0
    ts, rs, ps, ss = [], [], [], []
    stopped = False
    chunk = HOP * 2 * 50                     # 5 s of s16
    try:
        while True:
            if stop is not None and stop():
                stopped = True
                break
            b = ffbin.read_exact(child.stdout, chunk)
            if not b:
                break
            x = np.frombuffer(b[: len(b) // 2 * 2], np.int16).astype(
                np.float32) / 32768.0
            buf = np.concatenate([buf, x])
            # keep NFFT samples of look-ahead for the spectrogram window
            m = max(0, (len(buf) - NFFT) // HOP)
            if m == 0 and len(b) == chunk:
                continue
            if len(b) < chunk:
                m = len(buf) // HOP
            if m == 0:
                if len(b) < chunk:
                    break
                continue
            r, p, s = reduce(buf[: m * HOP + NFFT])
            r, p, s = r[:m], p[:m], s[:m]
            t = start + (n_out + np.arange(m)) * (HOP / RATE)
            buf = buf[m * HOP:]
            n_out += m
            ts.append(t)
            rs.append(r)
            ps.append(p)
            ss.append(s)
            if sum(len(x) for x in ts) >= BLOCK:
                wr.block(_block(np.concatenate(ts), np.concatenate(rs),
                                np.concatenate(ps), np.concatenate(ss)))
                ts, rs, ps, ss = [], [], [], []
            if progress is not None:
                progress({"stage": "sound", "t": float(t[-1]),
                          "samples": n_out})
            if len(b) < chunk:
                break
    finally:
        if ts:
            wr.block(_block(np.concatenate(ts), np.concatenate(rs),
                            np.concatenate(ps), np.concatenate(ss)))
        rc = child.wait(3)
        tail = child.tail()
        child.kill()
    footer = {"samples": n_out, "has_audio": True, "exit": rc,
              "ffmpeg_said": tail[-300:],
              "wall_s": round(time.monotonic() - t0, 2),
              "cache_bytes": wr.bytes}
    if stopped:
        wr.abort()
        try:
            os.unlink(part)
        except OSError:
            pass
        footer["stopped"] = True
        return footer
    wr.end(footer)
    os.replace(part, str(out_path))
    log.info("sound done %s: %d values, %.1f s wall", os.path.basename(path),
             n_out, footer["wall_s"])
    return footer
