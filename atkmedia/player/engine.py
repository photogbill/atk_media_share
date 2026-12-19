"""PlayerEngine -- our own player: two ffmpeg CHILD processes per open
position, one piping pictures at display size, one piping PCM.

Why not QMediaPlayer: it decodes inside the GUI process, which breaks D10
(a hostile file must not take ATK down). Why not VLC: D9 (no outside player).
This is the atkwatch ffdecode.py pattern applied to files: ffmpeg does the
decode (on the GPU when it can, shrunk in the decoder), we read raw frames of
a size WE chose, so nothing in the file's framing is trusted.

Clocks. Audio drives: while audio is playing at <= 2x, "now" is the start
position plus the samples the sound card has played (the host's sink reports
that). Muted, silent files and fast speeds use a wall clock. Every picture
carries the container timestamp ffmpeg reports for it (showinfo pts_time
with -copyts), never frame-count x rate (risk 3: VFR / broken timestamps).

Seek = kill both children and restart at -ss T (accurate seek: ffmpeg decodes
from the keyframe before T and drops pictures before T). A first picture can
be asked for with keyframe-only seek (`fast=True`) and then refined.

Qt-free; threads only. Nothing here blocks the caller: open/seek return at
once, pictures arrive in a small queue filled by a reader thread.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass

from .. import ffbin
from ..logging_setup import get_logger

log = get_logger("player")

_PTS = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*(-?[\d.]+)")

AUDIO_RATE = 48000
AUDIO_CH = 2
#: pictures queued ahead of the clock (at display size; 960x540x3 = 1.5 MB)
QUEUE_FRAMES = 12
#: GPU APIs this ffmpeg could not even start, for the whole run (a refused
#: API is not tried again for every chunk of a reel)
REFUSED = set()


def fit_box(width, height, box):
    """(w, h) inside box, keeping aspect, never enlarging; w multiple of 4,
    h multiple of 2. box (0, 0) -> native size (rounded)."""
    w, h = int(width or 0), int(height or 0)
    if w <= 0 or h <= 0:
        return 0, 0
    bw, bh = (box or (0, 0))[:2]
    s = 1.0
    if bw and bh:
        s = min(1.0, float(bw) / w, float(bh) / h)
    return max(4, int(w * s) // 4 * 4), max(2, int(h * s) // 2 * 2)


@dataclass
class Frame:
    pts: float            # seconds, container time base (absolute, -copyts)
    index: int            # n since this child started
    width: int
    height: int
    data: bytes           # bgr24, width*height*3

    def array(self):
        import numpy as np
        return np.frombuffer(self.data, np.uint8).reshape(
            self.height, self.width, 3)


def video_argv(ffmpeg, path, t, size, hw="", fast=False, start_time=0.0,
               max_fps=0.0, rotate_filter=""):
    """The picture child's command line (pure; testable)."""
    w, h = size
    argv = [ffmpeg, "-hide_banner", "-nostdin", "-nostats",
            "-loglevel", "level+info"]
    if hw:
        argv += ["-hwaccel", hw]
    if t > 0:
        argv += ["-ss", "%.4f" % (t + 0.0)]
        if fast:
            argv += ["-noaccurate_seek"]
    argv += ["-copyts", "-i", str(path), "-an", "-sn", "-dn",
             "-map", "0:v:0"]
    vf = []
    if max_fps and max_fps > 0:
        vf.append("fps=%g:round=down" % max_fps)
    if rotate_filter:
        vf.append(rotate_filter)
    vf.append("scale=%d:%d:flags=bilinear" % (w, h))
    vf.append("format=bgr24")
    vf.append("showinfo")
    argv += ["-vf", ",".join(vf), ] + ffbin.passthrough_args(ffmpeg) + [
             "-f", "rawvideo", "pipe:1"]
    return argv


def audio_argv(ffmpeg, path, t, rate=AUDIO_RATE, channels=AUDIO_CH,
               tempo=1.0):
    argv = [ffmpeg, "-hide_banner", "-nostdin", "-nostats",
            "-loglevel", "error"]
    if t > 0:
        argv += ["-ss", "%.4f" % t]
    argv += ["-i", str(path), "-vn", "-sn", "-dn", "-map", "0:a:0"]
    if tempo and abs(tempo - 1.0) > 1e-3:
        argv += ["-af", "atempo=%g" % max(0.5, min(2.0, tempo))]
    argv += ["-ac", str(channels), "-ar", str(rate), "-f", "s16le",
             "pipe:1"]
    return argv


class PlayerEngine:
    """One open file. Callbacks run on engine threads -- the host marshals
    them to the GUI (queued signals)."""

    def __init__(self, path, info, box=(960, 540), hw="auto",
                 ffmpeg=None, on_event=None, rotate_filter="", transform=None):
        self.path = str(path)
        self.info = info
        self.size = fit_box(info.width, info.height, box)
        self.ffmpeg = ffmpeg or ffbin.ffmpeg_path()
        self.hw_pref = hw
        self.hw = ""                    # what the current child uses
        self.hw_refused = set()
        self.on_event = on_event or (lambda kind, **kw: None)
        self.rotate_filter = rotate_filter
        #: view-only picture transform run in the READER thread, never the
        #: GUI's: fn(bgr ndarray) -> bgr ndarray (the fisheye dewarp)
        self.transform = transform
        self._v = None
        self._a = None
        self._gen = 0
        self._lock = threading.Lock()
        self.frames = deque()
        self._cv = threading.Condition()
        self.audio = deque()
        self.audio_bytes = 0
        self.start_pos = 0.0
        self.last_pts = None
        self.ended = False
        self.end_reason = ""
        self.has_audio = bool(getattr(info, "has_audio", False))
        #: (path, offset) -- play THIS audio file instead of the video's own
        #: (a restored track from Restore Audio). offset = the file position
        #: its t=0 belongs to. The video file is never touched.
        self.audio_override = None
        self.t_base = float(getattr(info, "start_time", 0.0) or 0.0)
        self.speed = 1.0
        self.max_fps = 0.0
        self.opened_at = 0.0
        self.first_frame_s = None

    # -- life -------------------------------------------------------------
    def _pick_hw(self):
        if self.hw_pref in ("", "off", "none", "cpu"):
            return ""
        modes = ffbin.hw_modes() if self.hw_pref == "auto" else (self.hw_pref,)
        for m in modes:
            if m not in self.hw_refused and m not in REFUSED:
                return m
        return ""

    def open(self, t=0.0, fast=False, audio=True, speed=1.0):
        """(Re)start at position t (seconds, container time). Returns at
        once; pictures arrive in self.frames."""
        self.close()
        with self._lock:
            self._gen += 1
            gen = self._gen
        self.start_pos = max(0.0, float(t))
        self.ended = False
        self.end_reason = ""
        self.last_pts = None
        self.speed = float(speed or 1.0)
        self.frames.clear()
        self.audio.clear()
        self.audio_bytes = 0
        self.opened_at = time.monotonic()
        self.first_frame_s = None
        self.hw = self._pick_hw()
        # above 2x the audio is muted; every picture is still decoded and
        # the display drops what it cannot show
        self.max_fps = 0.0
        argv = video_argv(self.ffmpeg, self.path, self.start_pos, self.size,
                          self.hw, fast=fast, max_fps=self.max_fps,
                          rotate_filter=self.rotate_filter)
        pending = deque()             # this child's timestamps only
        try:
            self._v = ffbin.Child(
                argv, on_stderr=lambda line, q=pending: self._on_vlog(line, q),
                name="play-v", bufsize=1 << 20)
        except OSError as e:
            self._finish(gen, "ffmpeg could not start: %s" % e)
            return
        threading.Thread(target=self._video_loop, args=(gen, self._v,
                                                        pending),
                         daemon=True, name="play-v-read").start()
        apath, apos = self.path, self.start_pos
        if self.audio_override:
            apath = str(self.audio_override[0])
            apos = max(0.0, self.start_pos - float(self.audio_override[1]))
        if audio and (self.has_audio or self.audio_override) and \
                self.speed <= 2.0:
            tempo = self.speed if abs(self.speed - 1.0) > 1e-3 else 1.0
            try:
                self._a = ffbin.Child(audio_argv(self.ffmpeg, apath,
                                                 apos, tempo=tempo),
                                      name="play-a", bufsize=1 << 16)
                threading.Thread(target=self._audio_loop,
                                 args=(gen, self._a), daemon=True,
                                 name="play-a-read").start()
            except OSError:
                log.warning("audio child could not start", exc_info=True)
                self._a = None
        log.info("open %s at %.3f s (%s, %dx%d, speed %.2fx, audio %s)",
                 self.path, self.start_pos, self.hw or "CPU", self.size[0],
                 self.size[1], self.speed, "on" if self._a else "off")

    def seek(self, t, fast=False, audio=True, speed=None):
        self.open(t, fast=fast, audio=audio,
                  speed=self.speed if speed is None else speed)

    def close(self):
        with self._lock:
            self._gen += 1
        for c in (self._v, self._a):
            if c is not None:
                c.kill()
        self._v = self._a = None
        with self._cv:
            self._cv.notify_all()

    def label(self):
        return ("GPU · %s" % self.hw.upper()) if self.hw else "CPU"

    # -- reading ----------------------------------------------------------
    def _on_vlog(self, line, pending):
        m = _PTS.search(line)
        if m and "Parsed_showinfo" in line:
            try:
                # container time -> position in the file (an MPEG-TS or a
                # camera MP4 can start at 1.4 s or 600 s; positions start
                # at 0 everywhere in Media)
                pending.append(float(m.group(3)) - self.t_base)
            except ValueError:
                pass
            return True
        low = line.lower()
        if self.hw and any(k in low for k in ffbin.HW_REFUSED):
            self.hw_refused.add(self.hw)
            log.warning("player: GPU (%s) turned this file down; ffmpeg "
                        "decodes it on the CPU: %s", self.hw, line)
            self.on_event("hw_refused", mode=self.hw, line=line)
        if line.startswith("[info]") or "[info]" in line[:12]:
            return True
        return False

    def _video_loop(self, gen, child, pending):
        w, h = self.size
        n = w * h * 3
        idx = 0
        out = child.stdout
        try:
            while gen == self._gen:
                data = ffbin.read_exact(out, n)
                if data is None or len(data) < n:
                    break
                # showinfo's stderr line can lag the picture by a moment
                pts = None
                for _ in range(200):
                    if pending:
                        pts = pending.popleft()
                        break
                    if gen != self._gen:
                        return
                    time.sleep(0.001)
                if pts is None:
                    pts = (self.last_pts or self.start_pos) + (
                        1.0 / (self.info.fps or 25.0))
                    log.debug("no showinfo pts for picture %d; estimated", idx)
                fr = Frame(pts, idx, w, h, data)
                tf = self.transform
                if tf is not None:
                    try:
                        import numpy as np
                        out = np.ascontiguousarray(tf(fr.array()))
                        fr = Frame(pts, idx, int(out.shape[1]),
                                   int(out.shape[0]), out.tobytes())
                    except Exception:                    # noqa: BLE001
                        log.debug("picture transform failed", exc_info=True)
                idx += 1
                if self.first_frame_s is None:
                    self.first_frame_s = time.monotonic() - self.opened_at
                    self.on_event("first_frame", pts=pts,
                                  after_s=self.first_frame_s)
                with self._cv:
                    while (len(self.frames) >= QUEUE_FRAMES
                           and gen == self._gen):
                        self._cv.wait(0.05)
                    if gen != self._gen:
                        return
                    self.frames.append(fr)
                    self.last_pts = pts
        except Exception:                                # noqa: BLE001
            log.debug("video loop", exc_info=True)
        if gen != self._gen:
            return
        rc = child.wait(2)
        tail = child.tail()
        if idx == 0 and self.hw and rc not in (0, None):
            # the GPU API could not even start (no device, driver missing):
            # ffmpeg exits instead of falling back -- retry on the CPU, once
            log.warning("player: %s decode could not start (%s); retrying "
                        "on the CPU", self.hw, tail)
            self.hw_refused.add(self.hw)
            REFUSED.add(self.hw)
            self.on_event("hw_refused", mode=self.hw, line=tail)
            if gen == self._gen:
                self.open(self.start_pos, audio=self._a is not None,
                          speed=self.speed)
            return
        dur = float(getattr(self.info, "duration", 0) or 0)
        last = self.last_pts
        why = "end of file"
        if rc not in (0, None) or (last is not None and dur and
                                    last < dur - 2.0):
            why = ("the file ends early: pictures stop at %s of %s%s"
                   % (_hms(last or 0), _hms(dur),
                      (" (ffmpeg: %s)" % tail) if tail else ""))
        elif idx == 0:
            why = "no picture could be decoded%s" % (
                (" (ffmpeg: %s)" % tail) if tail else "")
        self._finish(gen, why)

    def _audio_loop(self, gen, child):
        out = child.stdout
        try:
            while gen == self._gen:
                b = out.read(8192)
                if not b:
                    break
                with self._cv:
                    while self.audio_bytes > AUDIO_RATE * 4 * 2 and \
                            gen == self._gen:
                        self._cv.wait(0.05)        # 2 s buffered is plenty
                    if gen != self._gen:
                        return
                    self.audio.append(b)
                    self.audio_bytes += len(b)
        except Exception:                                # noqa: BLE001
            log.debug("audio loop", exc_info=True)

    def _finish(self, gen, why):
        if gen != self._gen:
            return
        self.ended = True
        self.end_reason = why
        log.info("player: %s (%s)", why, self.path)
        self.on_event("ended", reason=why)

    # -- consumer side ------------------------------------------------------
    def take_frame_for(self, clock):
        """The newest queued picture with pts <= clock (older ones dropped),
        or None. Never blocks."""
        best = None
        with self._cv:
            while self.frames and self.frames[0].pts <= clock + 1e-4:
                best = self.frames.popleft()
            if best is not None:
                self._cv.notify_all()
        return best

    def peek_first(self):
        with self._cv:
            return self.frames[0] if self.frames else None

    def wait_first_frame(self, timeout=5.0):
        """For tests/bench: block (NOT for the GUI) until a picture is
        queued. -> Frame or None."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            f = self.peek_first()
            if f is not None:
                return f
            if self.ended:
                return None
            time.sleep(0.002)
        return None

    def read_audio(self, nbytes):
        """Up to nbytes of PCM (s16le stereo 48 kHz). b'' if none queued."""
        out = bytearray()
        with self._cv:
            while self.audio and len(out) < nbytes:
                b = self.audio[0]
                need = nbytes - len(out)
                if len(b) <= need:
                    out += self.audio.popleft()
                else:
                    out += b[:need]
                    self.audio[0] = b[need:]
            self.audio_bytes -= len(out)
            self._cv.notify_all()
        return bytes(out)


def _hms(s):
    s = max(0.0, float(s or 0))
    return "%d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)
