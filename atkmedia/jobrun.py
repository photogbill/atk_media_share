"""One analysis job, as its own process (plan M3: jobs run in their own
low-priority processes). ATK starts:

    python -m atkmedia.jobrun SPEC.json

SPEC: {"id", "video", "activity_out", "sound_out", "mode", "hw",
       "ffmpeg", "ffprobe", "log", "identity", "info"(optional), "what"}

Progress goes to stdout as one JSON object per line; the job's full log to
SPEC["log"]. Exit 0 = done, 2 = stopped (stdin closed / STOP line), 1 =
failed. ffmpeg runs as a further child, in its own strict job object.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time


def _lower_priority():
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.WinDLL("kernel32")
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        else:
            os.nice(10)
    except Exception:                                    # noqa: BLE001
        pass


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    spec = json.loads(open(argv[0], encoding="utf-8").read())
    from . import activity, ffbin, sound
    from .logging_setup import job_logger
    log = job_logger(spec["log"], "job")
    _lower_priority()
    ffbin.configure(spec.get("ffmpeg", ""), spec.get("ffprobe", ""))
    stop = threading.Event()

    def watch_stdin():
        try:
            for line in sys.stdin:
                if line.strip().upper() == "STOP":
                    break
        except Exception:                                # noqa: BLE001
            pass
        stop.set()
    threading.Thread(target=watch_stdin, daemon=True).start()

    def say(obj):
        try:
            sys.stdout.write(json.dumps(obj) + "\n")
            sys.stdout.flush()
        except Exception:                                # noqa: BLE001
            pass

    t0 = time.monotonic()
    log.info("job %s start: %s (%s, hw=%s)", spec.get("id"), spec["video"],
             spec.get("mode"), spec.get("hw") or "cpu")
    try:
        info = ffbin.probe(spec["video"])
        if not info.ok:
            raise RuntimeError(info.reason)
        say({"stage": "probe", "duration": info.duration})
        what = spec.get("what") or ["movement", "sound"]
        out = {}
        prio = ffbin.BELOW_NORMAL
        if "movement" in what:
            out["movement"] = activity.run(
                spec["video"], spec["activity_out"], mode=spec.get("mode",
                                                                   "standard"),
                hw=spec.get("hw", ""), info=info, stop=stop.is_set,
                progress=say, identity=spec.get("identity"), priority=prio)
        if stop.is_set():
            say({"stage": "stopped"})
            log.info("job %s stopped", spec.get("id"))
            return 2
        if "sound" in what:
            out["sound"] = sound.run(spec["video"], spec["sound_out"],
                                     info=info, stop=stop.is_set,
                                     progress=say,
                                     identity=spec.get("identity"),
                                     priority=prio)
        if stop.is_set():
            say({"stage": "stopped"})
            return 2
        say({"stage": "done", "result": out,
             "wall_s": round(time.monotonic() - t0, 2)})
        log.info("job %s done in %.1f s", spec.get("id"),
                 time.monotonic() - t0)
        return 0
    except Exception as e:                               # noqa: BLE001
        log.exception("job %s failed", spec.get("id"))
        say({"stage": "failed", "error": str(e)[:500]})
        return 1


if __name__ == "__main__":
    sys.exit(main())
