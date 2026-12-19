"""Times: position in a file and wall-clock time (rule 3: show both)."""
from __future__ import annotations

import re
import time
from pathlib import Path

#: atkwatch chunk / clip names: <camid>__YYYYmmdd_HHMMSS[.mkv|__tag.mkv]
ATKWATCH_RE = re.compile(r"^(?P<cam>.+?)__(?P<stamp>\d{8}_\d{6})"
                         r"(?P<tag>__.+?)?\.(?P<ext>[A-Za-z0-9]+)$")
#: other recognisable date-times in a file name (DVRs, phones, body cams)
_GENERIC = (
    re.compile(r"(?P<y>20\d\d)[-_.]?(?P<mo>[01]\d)[-_.]?(?P<d>[0-3]\d)"
               r"[ T_-]?(?P<h>[0-2]\d)[-_.:]?(?P<mi>[0-5]\d)[-_.:]?"
               r"(?P<s>[0-5]\d)"),
)


def hms(seconds, frac=False) -> str:
    """Position in a file: 1:02:03 (or 1:02:03.4 with frac)."""
    s = max(0.0, float(seconds or 0.0))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if frac:
        return "%d:%02d:%04.1f" % (h, m, sec)
    return "%d:%02d:%02d" % (h, m, int(sec))


def hms2(seconds) -> str:
    """Always two-digit hours: 00:12:34 (the notes format)."""
    s = max(0.0, float(seconds or 0.0))
    return "%02d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)


def srt_time(seconds) -> str:
    ms = int(round(max(0.0, float(seconds)) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return "%02d:%02d:%02d,%03d" % (h, m, s, ms)


def parse_srt_time(text) -> float:
    m = re.match(r"^\s*(\d+):(\d\d):(\d\d)[,.](\d{1,3})\s*$", text)
    if not m:
        raise ValueError("not an SRT time: %r" % text)
    h, mi, s, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def wall(epoch) -> str:
    if epoch is None:
        return ""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(epoch)))


def wall_time_only(epoch) -> str:
    if epoch is None:
        return ""
    return time.strftime("%H:%M:%S", time.localtime(float(epoch)))


def stamp_epoch(stamp) -> "float | None":
    try:
        return time.mktime(time.strptime(stamp, "%Y%m%d_%H%M%S"))
    except (ValueError, OverflowError, TypeError):
        return None


def atkwatch_name(name):
    """-> (camera id, start epoch, tag or '') for an atkwatch file name,
    or None. A direct chunk has tag ''."""
    m = ATKWATCH_RE.match(Path(name).name)
    if not m:
        return None
    ep = stamp_epoch(m.group("stamp"))
    if ep is None:
        return None
    tag = (m.group("tag") or "")[2:]
    return m.group("cam"), ep, tag


def name_start_epoch(name):
    """The wall-clock start a file name carries, or None. atkwatch names
    first (exact), then generic yyyymmdd-hhmmss patterns."""
    a = atkwatch_name(name)
    if a is not None:
        return a[1]
    base = Path(name).stem
    for rx in _GENERIC:
        m = rx.search(base)
        if m:
            try:
                return time.mktime((int(m["y"]), int(m["mo"]), int(m["d"]),
                                    int(m["h"]), int(m["mi"]), int(m["s"]),
                                    0, 0, -1))
            except (ValueError, OverflowError):
                continue
    return None
