"""The analysis Queue (plan M3): jobs in their own low-priority processes,
a concurrency setting (default 2), pause, resume, STOP ALL. It lives in the
host, not in a page, so it keeps running when the operator is on another
workspace. A crashed job is reported with its log and NEVER retried in a
loop. Transcriptions (Whisper) are a separate lane of one: one Whisper at a
time is an ATK rule (D12: only on request).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import ffbin, harden
from .logging_setup import get_logger
from .sidecar import write_atomic

log = get_logger("jobs")

STATES = ("waiting", "running", "done", "failed", "stopped")


@dataclass
class Job:
    id: str
    kind: str                     # analyse | transcribe
    video: str
    label: str = ""
    mode: str = "standard"
    hw: str = ""
    status: str = "waiting"
    stage: str = ""
    progress: float = 0.0         # 0..1
    error: str = ""
    log: str = ""
    created: float = 0.0
    started: float = 0.0
    finished: float = 0.0
    duration: float = 0.0         # media seconds (for the estimate)
    source_id: str = ""
    extra: dict = field(default_factory=dict)

    def to_json(self):
        return asdict(self)


class JobQueue:
    """Thread-based scheduler; every callback runs on a worker thread (the
    host marshals to the GUI). `prepare(job)` -> spec dict (the host knows
    the sidecar paths); `transcriber(job, progress, stop)` runs a transcribe
    job in-thread (it talks to ATK's audio service, itself a process)."""

    #: in-thread job kinds and the lane each runs in (one job per lane at a
    #: time): Whisper and the vision model share the "model" lane so two
    #: models are never loaded on the card at once
    LANES = {"transcribe": "model", "vision": "model", "cleanup": "cleanup",
             "export": "export", "faces": "faces",
             # the Forensics audio tools share one lane: one case, one GPU
             "restore": "forensics", "hark": "forensics",
             "vprint": "forensics", "enrol": "forensics",
             "sendcase": "handoff"}

    def __init__(self, data_paths, prepare, *, concurrency=2,
                 transcriber=None, on_change=None, python=None,
                 engine_dir=None, finished=None, runners=None):
        self.paths = data_paths
        self.prepare = prepare
        self.transcriber = transcriber
        self.runners = dict(runners or {})
        if transcriber is not None:
            self.runners.setdefault("transcribe", transcriber)
        self.on_change = on_change or (lambda job: None)
        self.finished = finished or (lambda job: None)
        self.concurrency = max(1, int(concurrency))
        self.python = python or sys.executable
        self.engine_dir = str(engine_dir or Path(__file__).resolve().parents[1])
        self.jobs = []
        self._procs = {}
        self._stops = {}
        self._killed = set()
        self._lock = threading.RLock()
        self.paused = False
        self._wake = threading.Event()
        self._alive = True
        self.speed_xrt = {"standard": 30.0, "fast": 100.0, "thorough": 12.0}
        self._load_history()
        self._t = threading.Thread(target=self._loop, daemon=True,
                                   name="atkmedia-queue")
        self._t.start()

    # -- history ---------------------------------------------------------
    def _hist_file(self):
        return self.paths.root / "queue.json"

    def _load_history(self):
        try:
            data = json.loads(self._hist_file().read_text(encoding="utf-8"))
            for d in data.get("jobs", [])[-300:]:
                j = Job(**{k: d[k] for k in Job.__dataclass_fields__
                           if k in d})
                if j.status in ("running", "waiting"):
                    j.status = "stopped"          # ATK closed under it
                    j.stage = "stopped when ATK closed"
                self.jobs.append(j)
        except FileNotFoundError:
            pass
        except Exception:                                # noqa: BLE001
            log.warning("queue history unreadable", exc_info=True)

    def _save(self):
        with self._lock:
            data = {"jobs": [j.to_json() for j in self.jobs[-300:]]}
        try:
            write_atomic(self._hist_file(), json.dumps(data, indent=0))
        except OSError:
            log.debug("queue history not saved", exc_info=True)

    # -- adding -----------------------------------------------------------
    def add(self, video, kind="analyse", mode="standard", hw="", label="",
            duration=0.0, source_id="", extra=None):
        with self._lock:
            for j in self.jobs:
                if (j.video == str(video) and j.kind == kind
                        and j.status in ("waiting", "running")):
                    return j                      # already queued
            j = Job(uuid.uuid4().hex[:10], kind, str(video),
                    label or os.path.basename(str(video)), mode, hw,
                    created=time.time(), duration=float(duration or 0),
                    source_id=source_id, extra=dict(extra or {}))
            self.jobs.append(j)
        log.info("queued %s %s (%s)", kind, video, mode)
        self._changed(j)
        self._wake.set()
        return j

    def estimate_s(self, items, mode="standard"):
        """Seconds to analyse [(duration)] at the measured speed, spread
        over the concurrency."""
        x = self.speed_xrt.get(mode, 30.0)
        return sum(float(d or 0) for d in items) / max(1e-6, x) / \
            self.concurrency

    def learn_speed(self, job):
        if job.kind == "analyse" and job.duration and job.finished and \
                job.started and job.finished > job.started:
            x = job.duration / (job.finished - job.started)
            old = self.speed_xrt.get(job.mode, x)
            self.speed_xrt[job.mode] = 0.7 * old + 0.3 * x

    # -- control ------------------------------------------------------------
    def pause(self):
        self.paused = True
        log.info("queue paused (running jobs finish)")
        self._changed(None)

    def resume(self):
        self.paused = False
        log.info("queue resumed")
        self._changed(None)
        self._wake.set()

    def stop(self, job_id):
        with self._lock:
            j = next((x for x in self.jobs if x.id == job_id), None)
            if j is None:
                return
            if j.status == "waiting":
                j.status, j.stage = "stopped", "removed from the queue"
                self._changed(j)
                return
        self._kill(job_id)

    def stop_all(self):
        """Kill every analysis and decode child at once."""
        with self._lock:
            for j in self.jobs:
                if j.status == "waiting":
                    j.status, j.stage = "stopped", "Stop all"
            ids = list(self._procs) + list(self._stops)
        for jid in ids:
            self._kill(jid)
        log.warning("STOP ALL: %d running job(s) killed", len(ids))
        self._changed(None)

    def _kill(self, jid):
        self._killed.add(jid)
        ev = self._stops.get(jid)
        if ev is not None:
            ev.set()
        p = self._procs.get(jid)
        if p is None:
            return
        proc, job_handle = p
        try:
            proc.stdin.write(b"STOP\n")
            proc.stdin.flush()
        except Exception:                                # noqa: BLE001
            pass
        try:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except Exception:                                # noqa: BLE001
            try:
                proc.kill()
            except Exception:                            # noqa: BLE001
                pass
        if job_handle is not None:
            harden.close_job(job_handle)       # takes its ffmpeg with it

    def shutdown(self):
        self._alive = False
        self.stop_all()
        self._wake.set()

    def clear_finished(self):
        with self._lock:
            self.jobs = [j for j in self.jobs
                         if j.status in ("waiting", "running")]
        self._changed(None)

    def snapshot(self):
        with self._lock:
            return [Job(**j.to_json()) for j in self.jobs]

    def running(self):
        with self._lock:
            return [j for j in self.jobs if j.status == "running"]

    # -- the loop -----------------------------------------------------------
    def _changed(self, job):
        try:
            self.on_change(job)
        except Exception:                                # noqa: BLE001
            log.debug("on_change failed", exc_info=True)
        if job is None or job.status in ("done", "failed", "stopped"):
            self._save()

    def _loop(self):
        while self._alive:
            self._wake.wait(1.0)
            self._wake.clear()
            if self.paused:
                continue
            with self._lock:
                running = [j for j in self.jobs if j.status == "running"]
                n_an = sum(1 for j in running if j.kind == "analyse")
                busy = {self.LANES.get(j.kind) for j in running
                        if j.kind != "analyse"}
                todo = []
                for j in self.jobs:
                    if j.status != "waiting":
                        continue
                    lane = self.LANES.get(j.kind)
                    if j.kind == "analyse":
                        if n_an < self.concurrency:
                            todo.append(j)
                            n_an += 1
                    elif lane is not None and lane not in busy:
                        todo.append(j)
                        busy.add(lane)
                for j in todo:
                    j.status, j.started, j.stage = "running", time.time(), \
                        "starting"
            for j in todo:
                self._changed(j)
                target = (self._run_analyse if j.kind == "analyse"
                          else self._run_in_thread)
                threading.Thread(target=target, args=(j,), daemon=True,
                                 name="atkmedia-job-%s" % j.id).start()

    def _done(self, j, status, stage="", error=""):
        with self._lock:
            j.status, j.finished = status, time.time()
            if stage:
                j.stage = stage
            if error:
                j.error = error
            if status == "done":
                j.progress = 1.0
            self._procs.pop(j.id, None)
            self._stops.pop(j.id, None)
        self.learn_speed(j) if status == "done" else None
        log.info("job %s %s: %s %s", j.id, status, j.video, error or "")
        self._changed(j)
        try:
            self.finished(j)
        except Exception:                                # noqa: BLE001
            log.debug("finished callback failed", exc_info=True)
        self._wake.set()

    def _run_analyse(self, j):
        try:
            spec = self.prepare(j)
        except Exception as e:                           # noqa: BLE001
            log.exception("job %s could not be prepared", j.id)
            self._done(j, "failed", "could not start", str(e))
            return
        if spec is None:
            self._done(j, "stopped", "nothing to do")
            return
        logf = self.paths.job_logs() / ("%s.log" % j.id)
        j.log = str(logf)
        spec.update({"id": j.id, "log": str(logf),
                     "ffmpeg": ffbin.ffmpeg_path(),
                     "ffprobe": ffbin.ffprobe_path(),
                     "mode": j.mode, "hw": j.hw})
        spec_file = self.paths.job_logs() / ("%s.spec.json" % j.id)
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        env = harden.child_env()
        env["PYTHONPATH"] = self.engine_dir
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = ffbin.NO_WINDOW | ffbin.BELOW_NORMAL
        else:
            kw["start_new_session"] = True
        try:
            proc = subprocess.Popen(
                [self.python, "-m", "atkmedia.jobrun", str(spec_file)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, env=env, cwd=self.engine_dir,
                close_fds=True, **kw)
        except OSError as e:
            self._done(j, "failed", "could not start", str(e))
            return
        hjob, _err = harden.job_kill_on_close(proc)
        with self._lock:
            self._procs[j.id] = (proc, hjob)
        err_tail = []

        def drain_err():
            for raw in iter(proc.stderr.readline, b""):
                err_tail.append(raw.decode("utf-8", "replace").rstrip())
                del err_tail[:-30]
        threading.Thread(target=drain_err, daemon=True).start()
        result = {}
        for raw in iter(proc.stdout.readline, b""):
            try:
                msg = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                continue
            st = msg.get("stage", "")
            if st in ("movement", "sound"):
                dur = j.duration or 0
                part = (float(msg.get("t") or 0) / dur) if dur else 0.0
                j.progress = min(0.99, (0.0 if st == "movement" else 0.8) +
                                 (0.8 if st == "movement" else 0.2) * part)
                j.stage = "%s %s" % (st, _hms(msg.get("t") or 0))
                self._changed(j)
            elif st == "probe":
                j.duration = float(msg.get("duration") or j.duration or 0)
            elif st == "done":
                result = msg.get("result") or {}
            elif st == "failed":
                j.error = msg.get("error") or ""
        rc = proc.wait()
        if hjob is not None:
            harden.close_job(hjob)
        for s_ in (proc.stdin, proc.stdout, proc.stderr):
            try:
                s_.close()
            except Exception:                            # noqa: BLE001
                pass
        j.extra["result"] = result
        if rc == 0:
            self._done(j, "done", "done")
        elif rc == 2 or j.status == "stopped" or self._stopped(j):
            self._done(j, "stopped", "stopped")
        else:
            tail = _tail(logf) or "\n".join(err_tail[-8:])
            self._done(j, "failed", "failed (exit %s)" % rc,
                       (j.error or "the job ended unexpectedly") +
                       ("\n--- job log ---\n" + tail if tail else ""))

    def _stopped(self, j):
        return j.id in self._killed

    def _run_in_thread(self, j):
        fn = self.runners.get(j.kind)
        if fn is None:
            self._done(j, "failed", "", "%s is not available here" % j.kind)
            return
        ev = threading.Event()
        with self._lock:
            self._stops[j.id] = ev

        def progress(text, frac=None):
            j.stage = str(text)[:120]
            if frac is not None:
                j.progress = float(frac)
            self._changed(j)
        try:
            fn(j, progress, ev.is_set)
            if ev.is_set():
                self._done(j, "stopped", "stopped")
            else:
                self._done(j, "done", "done")
        except Exception as e:                           # noqa: BLE001
            log.exception("%s job %s failed", j.kind, j.id)
            self._done(j, "stopped" if ev.is_set() else "failed",
                       "failed", str(e))


def _hms(s):
    s = max(0, int(float(s or 0)))
    return "%d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)


def _tail(path, n=20):
    try:
        lines = Path(path).read_text(encoding="utf-8",
                                     errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return ""
