"""Comprehensive logging -- Bill's development rule: log enough to debug after
the fact. A rotating file handler under the data root's logs/ plus console.
Copied from atk_share (not imported), so the modules evolve separately.
"""

import hashlib
import logging
import re
from logging.handlers import RotatingFileHandler

_CONFIGURED = False
_FMT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"

# --- privacy: strip IP addresses + embedded credentials from every log line --
# Bill, 2026-11-05: "leave out all IP information for privacy" so the logs can
# be shared. An IP becomes a STABLE token (ip#abcd) -- same host, same token --
# so a camera can still be followed across lines without exposing its address.
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_USERINFO = re.compile(r"(\w+://)[^@/\s]+@")


def _ip_token(m):
    return "ip#" + hashlib.sha1(m.group(0).encode("utf-8")).hexdigest()[:4]


def redact(text):
    """Return `text` with IPv4 addresses and URL credentials removed (stable
    tokens kept for correlation). Never raises."""
    try:
        text = _USERINFO.sub(r"\1<creds>@", str(text))
        return _IPV4.sub(_ip_token, text)
    except Exception:                                    # noqa: BLE001
        return str(text)


class RedactFilter(logging.Filter):
    """Rewrites each record's final message IP-free. Attached to the HANDLERS,
    so it covers every atkmedia line -- console, rotating file, and the UI
    Activity tab -- including records from child loggers that propagate up."""

    def filter(self, record):
        try:
            record.msg = redact(record.getMessage())
            record.args = ()
        except Exception:                                # noqa: BLE001
            pass
        return True


def setup_logging(logs_dir=None, level: int = logging.INFO) -> None:
    """Attach handlers to the 'atkmedia' logger once. logs_dir is a Path/str on
    D: (from DataPaths.logs()); if None, only console logging is configured.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    logger = logging.getLogger("atkmedia")
    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter(_FMT)
    redactor = RedactFilter()

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console.addFilter(redactor)
    logger.addHandler(console)

    if logs_dir is not None:
        from pathlib import Path

        path = Path(logs_dir) / "atkmedia.log"
        fh = RotatingFileHandler(
            path, maxBytes=5_000_000, backupCount=10, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        fh.addFilter(redactor)
        logger.addHandler(fh)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Child logger under the 'atkmedia' root, e.g. get_logger('library')."""
    return logging.getLogger("atkmedia").getChild(name)


def job_logger(log_file, name="job"):
    """A logger for ONE analysis/decode job process: its own plain file (so
    two processes never fight over one rotating log on Windows) plus stderr.
    The parent reads the file back when a job fails ("reported with its
    log"). Never raises."""
    logger = logging.getLogger("atkmedia").getChild(name)
    logger.setLevel(logging.DEBUG)
    try:
        root = logging.getLogger("atkmedia")
        root.propagate = False
        if not any(isinstance(h, logging.FileHandler)
                   and getattr(h, "baseFilename", "") == str(log_file)
                   for h in root.handlers):
            fh = logging.FileHandler(str(log_file), encoding="utf-8")
            fh.setFormatter(logging.Formatter(_FMT))
            fh.addFilter(RedactFilter())
            root.addHandler(fh)
            root.setLevel(logging.DEBUG)
    except Exception:                                    # noqa: BLE001
        pass
    return logger
