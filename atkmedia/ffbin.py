"""ffmpeg / ffprobe as CHILD processes -- the only way atkmedia decodes.

D10: Storage downloads and folder drops are untrusted files. A decoder crash
or exploit must not take ATK with it, so every decode is an ffmpeg.exe child
in a locked-down Job Object (harden.job_for: kill-on-close, one process,
memory cap, no clipboard/desktop), with a trimmed environment. One ffmpeg for
all of ATK: the host passes ATK's bin\\ffmpeg paths in; PATH is only the
fallback for test boxes.

ffprobe output is JSON we parse; ffmpeg output is raw pixels or PCM of a size
WE asked for -- neither side trusts the file's own framing.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field

from . import harden
from .logging_setup import get_logger

log = get_logger("ffbin")

_FFMPEG = ""
_FFPROBE = ""

#: memory cap for a decode child (MB). A hostile file cannot eat the machine.
DECODE_MEM_MB = 2048

NO_WINDOW = 0x08000000 if os.name == "nt" else 0        # CREATE_NO_WINDOW
#: Windows BELOW_NORMAL_PRIORITY_CLASS / IDLE_PRIORITY_CLASS
BELOW_NORMAL = 0x00004000 if os.name == "nt" else 0
IDLE = 0x00000040 if os.name == "nt" else 0


def configure(ffmpeg="", ffprobe=""):
    """The host tells the engine where ATK's own ffmpeg lives."""
    global _FFMPEG, _FFPROBE
    if ffmpeg:
        _FFMPEG = str(ffmpeg)
    if ffprobe:
        _FFPROBE = str(ffprobe)
    log.info("ffmpeg=%s ffprobe=%s", ffmpeg_path(), ffprobe_path())


def ffmpeg_path() -> str:
    return _FFMPEG or os.environ.get("ATKMEDIA_FFMPEG", "") \
        or shutil.which("ffmpeg") or ""


def ffprobe_path() -> str:
    if _FFPROBE:
        return _FFPROBE
    env = os.environ.get("ATKMEDIA_FFPROBE", "")
    if env:
        return env
    ff = ffmpeg_path()
    if ff:
        cand = os.path.join(os.path.dirname(ff),
                            "ffprobe.exe" if ff.lower().endswith(".exe")
                            else "ffprobe")
        if os.path.isfile(cand):
            return cand
    return shutil.which("ffprobe") or ""


def child_env():
    return harden.child_env()


class Child:
    """One ffmpeg/ffprobe child: Popen + job object + a stderr tail thread.
    `on_stderr(line)` (optional) sees every stderr line (showinfo parsing)."""

    def __init__(self, argv, *, stdin=False, on_stderr=None, priority=0,
                 mem_mb=DECODE_MEM_MB, name="ffmpeg", bufsize=0):
        self.argv = [str(a) for a in argv]
        self.name = name
        self.err = deque(maxlen=40)
        self.on_stderr = on_stderr
        self.job = None
        self.applied = []
        flags = NO_WINDOW | (priority or 0)
        self.proc = subprocess.Popen(
            self.argv, stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=flags, close_fds=True, bufsize=bufsize,
            env=child_env())
        try:
            self.job, self.applied, jerr = harden.job_for(self.proc, mem_mb)
            if jerr and harden.IS_WIN:
                log.warning("%s pid %s: job object not applied (%s)",
                            name, self.proc.pid, jerr)
        except Exception:                                # noqa: BLE001
            log.debug("job object failed", exc_info=True)
        log.debug("%s pid %s started (%s): %s", name, self.proc.pid,
                  ", ".join(self.applied) or "no lock-down on this OS",
                  " ".join(self.argv[1:]))
        self._t = threading.Thread(target=self._err_loop, daemon=True,
                                   name="%s-err" % name)
        self._t.start()

    @property
    def stdout(self):
        return self.proc.stdout

    def _err_loop(self):
        try:
            for raw in iter(self.proc.stderr.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                cb = self.on_stderr
                if cb is not None:
                    try:
                        if cb(line):
                            continue           # consumed (e.g. showinfo)
                    except Exception:                    # noqa: BLE001
                        pass
                if "[info]" in line[:80]:
                    continue                   # chatter, not a reason
                self.err.append(line)
        except Exception:                                # noqa: BLE001
            pass

    def tail(self, n=4) -> str:
        t = [x for x in list(self.err)[-n:] if x]
        return " | ".join(t)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def wait(self, timeout=None):
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def kill(self):
        p = self.proc
        try:
            if p.poll() is None:
                p.kill()
        except Exception:                                # noqa: BLE001
            pass
        for s in (p.stdout, p.stderr, p.stdin):
            try:
                if s is not None:
                    s.close()
            except Exception:                            # noqa: BLE001
                pass
        try:
            p.wait(timeout=2)
        except Exception:                                # noqa: BLE001
            pass
        if self.job is not None:
            harden.close_job(self.job)
            self.job = None

    close = kill


def read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            return bytes(buf) if buf else None
        buf += chunk
    return bytes(buf)


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------
class ProbeError(RuntimeError):
    """ffprobe could not read the file; the message is for the operator."""


@dataclass
class MediaInfo:
    path: str
    ok: bool = True
    reason: str = ""             # why not playable, in plain words
    duration: float = 0.0
    start_time: float = 0.0      # container start (first pts), seconds
    width: int = 0
    height: int = 0
    fps: float = 0.0
    vcodec: str = ""
    has_video: bool = False
    has_audio: bool = False
    acodec: str = ""
    sample_rate: int = 0
    channels: int = 0
    rotation: int = 0
    container: str = ""
    bit_rate: int = 0
    vfr: bool = False            # avg and r_frame_rate disagree (cheap cams)
    raw: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d.pop("raw", None)
        return d

    @classmethod
    def from_json(cls, d):
        d = dict(d or {})
        keep = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**keep)


def _rate(text) -> float:
    try:
        num, _, den = str(text).partition("/")
        v = float(num) / float(den or 1)
        return v if 0 < v < 1000 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def parse_probe(path, data) -> MediaInfo:
    """ffprobe JSON -> MediaInfo (pure; testable)."""
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    mi = MediaInfo(path=str(path), raw=data)
    mi.container = str(fmt.get("format_name") or "")
    try:
        mi.bit_rate = int(fmt.get("bit_rate") or 0)
    except (TypeError, ValueError):
        mi.bit_rate = 0
    v = next((s for s in streams if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    try:
        mi.duration = float(fmt.get("duration") or
                            (v or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        mi.duration = 0.0
    try:
        mi.start_time = float(fmt.get("start_time") or 0.0)
    except (TypeError, ValueError):
        mi.start_time = 0.0
    if v is not None:
        mi.has_video = True
        mi.vcodec = str(v.get("codec_name") or "")
        mi.width = int(v.get("width") or 0)
        mi.height = int(v.get("height") or 0)
        avg, rr = _rate(v.get("avg_frame_rate")), _rate(v.get("r_frame_rate"))
        mi.fps = avg or rr or 0.0
        mi.vfr = bool(avg and rr and abs(avg - rr) / max(avg, rr) > 0.05)
        rot = 0
        try:
            rot = int((v.get("tags") or {}).get("rotate") or 0)
        except (TypeError, ValueError):
            rot = 0
        for sd in v.get("side_data_list") or []:
            if "rotation" in sd:
                try:
                    rot = int(-float(sd["rotation"])) % 360
                except (TypeError, ValueError):
                    pass
        mi.rotation = rot % 360
    if a is not None:
        mi.has_audio = True
        mi.acodec = str(a.get("codec_name") or "")
        try:
            mi.sample_rate = int(a.get("sample_rate") or 0)
            mi.channels = int(a.get("channels") or 0)
        except (TypeError, ValueError):
            pass
    if not mi.has_video:
        mi.ok, mi.reason = False, "no video stream in this file"
    elif mi.width <= 0 or mi.height <= 0:
        mi.ok, mi.reason = False, ("ffprobe found a %s video stream but no "
                                   "picture size -- not playable" % mi.vcodec)
    return mi


def probe(path, timeout=60) -> MediaInfo:
    """Run ffprobe (a child, job-object locked) on `path`. Never raises for an
    unreadable file: returns MediaInfo(ok=False, reason=...). Raises
    ProbeError only when ffprobe itself is missing."""
    exe = ffprobe_path()
    if not exe:
        raise ProbeError("ffprobe was not found (ATK's bin\\ffmpeg) -- "
                         "get_tools.bat fetches it")
    argv = [exe, "-v", "error", "-print_format", "json", "-show_streams",
            "-show_format", str(path)]
    try:
        c = Child(argv, name="ffprobe", mem_mb=512)
    except OSError as e:
        raise ProbeError("ffprobe could not start: %s" % e) from e
    out = b""
    try:
        out = c.proc.stdout.read()
    finally:
        rc = c.wait(timeout)
        tail = c.tail()
        c.kill()
    if rc is None:
        return MediaInfo(path=str(path), ok=False,
                         reason="ffprobe took longer than %d s" % timeout)
    if rc != 0:
        why = tail or "ffprobe exit %s" % rc
        return MediaInfo(path=str(path), ok=False,
                         reason="not playable: %s" % why[:300])
    try:
        data = json.loads(out.decode("utf-8", "replace") or "{}")
    except ValueError:
        return MediaInfo(path=str(path), ok=False,
                         reason="ffprobe returned something unreadable")
    mi = parse_probe(path, data)
    log.info("probe %s: ok=%s %s %dx%d %.3f fps dur=%.1f s audio=%s%s",
             os.path.basename(str(path)), mi.ok, mi.vcodec, mi.width,
             mi.height, mi.fps, mi.duration, mi.has_audio,
             " VFR" if mi.vfr else "")
    return mi


def hw_modes():
    """Decode APIs worth asking ffmpeg for on this OS, best first."""
    if os.name == "nt":
        return ("d3d11va", "cuda")
    return ("cuda", "vaapi")


#: ffmpeg's log words meaning the GPU refused and it fell back inside itself
#: (from atkwatch's ffdecode.py, the proven list)
HW_REFUSED = ("failed setup for format", "hwaccel initialisation returned",
              "hardware accelerated", "no device available for decoder",
              "device creation failed", "failed to create",
              "cannot load", "could not dynamically load")


_MAJOR = {}


def ff_major(ffmpeg=None) -> int:
    """ffmpeg's major version (asked once per binary; 0 if unknown)."""
    exe = str(ffmpeg or ffmpeg_path())
    if exe in _MAJOR:
        return _MAJOR[exe]
    v = 0
    try:
        out = subprocess.run([exe, "-hide_banner", "-version"],
                             capture_output=True, text=True, timeout=20,
                             creationflags=NO_WINDOW)
        import re as _re
        m = _re.search(r"version\s+n?(\d+)", out.stdout or "")
        if m:
            v = int(m.group(1))
        elif "version N-" in (out.stdout or "") or "git" in (out.stdout or ""):
            v = 99                       # a nightly: newest options
    except Exception:                                    # noqa: BLE001
        v = 0
    _MAJOR[exe] = v
    return v


def passthrough_args(ffmpeg=None):
    """Keep every picture with its own timestamp. -fps_mode is ffmpeg >= 5.1;
    the old spelling -vsync works on 4.x (test boxes)."""
    return (["-fps_mode", "passthrough"] if ff_major(ffmpeg) >= 5
            else ["-vsync", "passthrough"])
