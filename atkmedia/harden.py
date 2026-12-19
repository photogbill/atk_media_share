"""Lock-down for decoder child processes (stdlib + ctypes only).
Copied from atkwatch/streams/harden.py (not imported; atk_share precedent).

Why (Bill, 2026-11-20): a compromised camera could serve a stream crafted to
exploit a bug in a video decoder. Decoding in a SEPARATE process means such a
stream can at worst take down that process, not ATK. These settings make that
process as useless as practical to an attacker who did get code running in
it. Everything here is best effort: each step that fails is reported, and the
decoder still runs.

Windows, applied by ATK to the child (a Job Object):
  * kill-on-close       the decoder dies with ATK, never left running
  * 1 active process    it cannot start any other program
  * memory cap          a runaway/hostile stream cannot eat the machine
  * die on crash        no "Python has stopped working" box; ATK sees it
  * UI restrictions     no clipboard read/write, no other windows' handles,
                        no system settings, no logoff/shutdown, no desktop
Windows, applied by the child to itself (process mitigation policies):
  * no child processes  (a second, independent block on starting programs)
  * no remote images    no DLLs from network shares / low-integrity files
  * no extension points no AppInit / legacy hook DLLs injected
  * no dynamic code     OPTIONAL (atkwatch.sandbox_strict): blocks making
                        new executable memory; off by default because it has
                        not been proven on Bill's machine yet
Linux/macOS (test boxes): a memory cap (RLIMIT_AS) and no core dumps.
"""
from __future__ import annotations

import os
import sys

IS_WIN = sys.platform.startswith("win")

# Job object constants
_JOB_EXT_LIMIT_INFO = 9
_JOB_BASIC_UI = 4
_LIMIT_ACTIVE_PROCESS = 0x00000008
_LIMIT_PROCESS_MEMORY = 0x00000100
_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_UI_ALL = 0x000000FF


def _win_job_structs():
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    class UI(ctypes.Structure):
        _fields_ = [("UIRestrictionsClass", wintypes.DWORD)]
    return EXTENDED, UI


def job_for(proc, mem_limit_mb=2048):
    """Put a just-started subprocess.Popen into its own locked-down Job
    Object. -> (job handle or None, [what was applied], error text)."""
    if not IS_WIN:
        return None, [], "not Windows"
    applied = []
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE,
                                                 wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None, [], "CreateJobObject failed (%d)" % ctypes.get_last_error()
        EXTENDED, UI = _win_job_structs()
        ext = EXTENDED()
        ext.BasicLimitInformation.LimitFlags = (
            _LIMIT_KILL_ON_JOB_CLOSE | _LIMIT_ACTIVE_PROCESS
            | _LIMIT_DIE_ON_UNHANDLED_EXCEPTION | _LIMIT_PROCESS_MEMORY)
        ext.BasicLimitInformation.ActiveProcessLimit = 1
        ext.ProcessMemoryLimit = int(mem_limit_mb) * 1024 * 1024
        if k32.SetInformationJobObject(job, _JOB_EXT_LIMIT_INFO,
                                       ctypes.byref(ext), ctypes.sizeof(ext)):
            applied += ["kill-on-close", "1 process", "%d MB cap" % mem_limit_mb,
                        "die-on-crash"]
        ui = UI(_UI_ALL)
        if k32.SetInformationJobObject(job, _JOB_BASIC_UI, ctypes.byref(ui),
                                       ctypes.sizeof(ui)):
            applied.append("no clipboard/desktop/other windows")
        handle = getattr(proc, "_handle", None)
        if handle is None or not k32.AssignProcessToJobObject(
                job, wintypes.HANDLE(int(handle))):
            err = ctypes.get_last_error()
            k32.CloseHandle(job)
            return None, [], "AssignProcessToJobObject failed (%d)" % err
        return job, applied, ""
    except Exception as e:                               # noqa: BLE001
        return None, applied, "job object: %s" % e


def close_job(job):
    if not job or not IS_WIN:
        return
    try:
        import ctypes
        ctypes.WinDLL("kernel32").CloseHandle(job)
    except Exception:                                    # noqa: BLE001
        pass


def self_mitigate(strict=False, mem_limit_mb=2048):
    """Called by the decoder child on itself, AFTER its imports.
    -> [what was applied], [what failed]."""
    ok, bad = [], []
    if IS_WIN:
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            # no crash dialogs -- a crash must just end the process
            try:
                k32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
                ok.append("no crash dialogs")
            except Exception:                            # noqa: BLE001
                bad.append("SetErrorMode")
            fn = getattr(k32, "SetProcessMitigationPolicy", None)
            if fn is None:
                bad.append("mitigation policies (Windows too old)")
            else:
                fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
                pol = [(6, 0x1, "no extension points"),
                       (10, 0x1 | 0x2, "no remote/low-label DLLs"),
                       (13, 0x1, "no child processes")]
                if strict:
                    pol.append((2, 0x1, "no dynamic code"))
                for policy, flags, name in pol:
                    v = wintypes.DWORD(flags)
                    if fn(policy, ctypes.byref(v), ctypes.sizeof(v)):
                        ok.append(name)
                    else:
                        bad.append("%s (%d)" % (name, ctypes.get_last_error()))
        except Exception as e:                           # noqa: BLE001
            bad.append("mitigations: %s" % e)
    else:
        try:
            import resource
            lim = int(mem_limit_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
            ok.append("%d MB cap" % mem_limit_mb)
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            ok.append("no core dumps")
        except Exception as e:                           # noqa: BLE001
            bad.append("rlimit: %s" % e)
    return ok, bad


def child_env():
    """A trimmed environment for the decoder: no PYTHON* variables (no
    PYTHONPATH / PYTHONSTARTUP code injection); the rest kept so DLLs and
    temp folders still resolve."""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("PYTHON")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def job_kill_on_close(proc, mem_limit_mb=4096):
    """A looser job for OUR OWN worker processes (atkmedia.jobrun): it dies
    with ATK and has a memory cap, but may start its ffmpeg children (each of
    which then gets its own strict job, nested). -> (job or None, error)."""
    if not IS_WIN:
        return None, "not Windows"
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE,
                                                 wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None, "CreateJobObject failed"
        EXTENDED, _UI = _win_job_structs()
        ext = EXTENDED()
        ext.BasicLimitInformation.LimitFlags = (
            _LIMIT_KILL_ON_JOB_CLOSE | _LIMIT_DIE_ON_UNHANDLED_EXCEPTION
            | _LIMIT_PROCESS_MEMORY)
        ext.ProcessMemoryLimit = int(mem_limit_mb) * 1024 * 1024
        k32.SetInformationJobObject(job, _JOB_EXT_LIMIT_INFO,
                                    ctypes.byref(ext), ctypes.sizeof(ext))
        handle = getattr(proc, "_handle", None)
        if handle is None or not k32.AssignProcessToJobObject(
                job, wintypes.HANDLE(int(handle))):
            k32.CloseHandle(job)
            return None, "AssignProcessToJobObject failed"
        return job, ""
    except Exception as e:                               # noqa: BLE001
        return None, str(e)
