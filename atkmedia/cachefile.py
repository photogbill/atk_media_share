"""The cache container: append-only blocks, readable while still growing.

    b"ATKMC1\\n"
    b"HDR" u32 len  json            what was analysed, how
    b"BLK" u32 len  zlib(payload)   one block (~one minute of samples)
    ...
    b"END" u32 len  json            final stats (absent while running)

A reader takes every complete block it finds, so the timeline can fill in
while a job is still writing, and a crashed job leaves a valid prefix.
"""
from __future__ import annotations

import json
import struct
import zlib

MAGIC = b"ATKMC1\n"


class Writer:
    def __init__(self, path, header):
        self.path = str(path)
        self.fh = open(self.path, "wb")
        self.fh.write(MAGIC)
        self._put(b"HDR", json.dumps(header).encode("utf-8"))
        self.bytes = 0

    def _put(self, tag, data):
        self.fh.write(tag + struct.pack("<I", len(data)) + data)
        self.fh.flush()

    def block(self, payload: bytes):
        z = zlib.compress(payload, 6)
        self._put(b"BLK", z)
        self.bytes += len(z)

    def end(self, footer):
        self._put(b"END", json.dumps(footer).encode("utf-8"))
        self.fh.close()

    def abort(self):
        try:
            self.fh.close()
        except Exception:                                # noqa: BLE001
            pass


def read(path):
    """-> (header dict, [payload bytes...], footer dict or None)."""
    header, blocks, footer = {}, [], None
    with open(path, "rb") as fh:
        if fh.read(len(MAGIC)) != MAGIC:
            raise ValueError("not an atkmedia cache file")
        while True:
            head = fh.read(7)
            if len(head) < 7:
                break
            tag, n = head[:3], struct.unpack("<I", head[3:])[0]
            data = fh.read(n)
            if len(data) < n:
                break                       # still being written
            if tag == b"HDR":
                header = json.loads(data.decode("utf-8"))
            elif tag == b"BLK":
                try:
                    blocks.append(zlib.decompress(data))
                except zlib.error:
                    break
            elif tag == b"END":
                footer = json.loads(data.decode("utf-8"))
            else:
                break
    return header, blocks, footer
