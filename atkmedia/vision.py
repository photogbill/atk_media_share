"""M9: a vision model looks at each event peak (plan M9 items 1 and 2).

For every movement event, the picture at its peak is grabbed (an ffmpeg
child, at a size a vision model reads well) and shown to the vision model
ATK has loaded, with one short question: what is moving here -- people,
vehicles, animals, or nothing -- and one sentence on what is seen. The
answer becomes a SUGGESTED note the analyst keeps or drops; nothing is
written into the notes until he keeps it.

The same answers give the PERSON / VEHICLE / ANIMAL lanes ("show only
people"). Said plainly: these are the model's reading of ONE picture per
event, not a frame-by-frame object detector. They are coloured as model
suggestions everywhere they appear.

`ask(messages) -> str` is INJECTED by the host (ATK's loaded model, the
Dark Video page's way); this module never imports a model.
"""
from __future__ import annotations

import base64
import json
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import thumbs
from .logging_setup import get_logger

log = get_logger("vision")

LOOK_W, LOOK_H = 768, 432
MAX_PER_FILE = 120               # a busy file is looked at, not a thousand
WHO = ("person", "vehicle", "animal")
TAG_OF = {"person": "Person", "vehicle": "Vehicle", "animal": "Animal"}

PROMPT = (
    "This is one frame from a security camera, at a moment when something "
    "changed in the picture{where}. Look carefully, including in the dark "
    "and at small, distant shapes.\n"
    "Answer ONLY with JSON, nothing before or after it:\n"
    '{{"people": <how many people you can see, 0 if none>, '
    '"vehicles": <how many vehicles>, "animals": <how many animals>, '
    '"what": "<one short sentence: what is happening>", '
    '"sure": "<high|medium|low>"}}\n'
    "If you cannot tell what changed, say so in \"what\" and use 0s.")


def png_bytes(img_bgr):
    """PNG bytes of a BGR ndarray (no file)."""
    import struct
    import zlib
    import numpy as np
    img = np.asarray(img_bgr, np.uint8)
    h, w = img.shape[:2]
    rgb = img[:, :, ::-1]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def message_for(img_bgr, where=""):
    uri = "data:image/png;base64," + base64.b64encode(
        png_bytes(img_bgr)).decode("ascii")
    w = (" (mostly around the %s of the frame)" % where) if where else ""
    return [{"role": "user", "content": [
        {"type": "text", "text": PROMPT.format(where=w)},
        {"type": "image_url", "image_url": {"url": uri}}]}]


def where_words(x, y):
    v = "top" if y < 0.34 else ("bottom" if y > 0.66 else "middle")
    h = "left" if x < 0.34 else ("right" if x > 0.66 else "centre")
    return "centre" if (v, h) == ("middle", "centre") else "%s %s" % (v, h)


def _int(v):
    try:
        return max(0, int(float(v)))
    except (TypeError, ValueError):
        return 0


def parse(reply):
    """The model's reply -> dict (people, vehicles, animals, what, sure,
    ok). Tolerates prose around the JSON, a think block, code fences."""
    text = str(reply or "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    out = {"people": 0, "vehicles": 0, "animals": 0, "what": "",
           "sure": "low", "ok": False}
    if m:
        try:
            d = json.loads(m.group(0))
            out.update(people=_int(d.get("people")),
                       vehicles=_int(d.get("vehicles")),
                       animals=_int(d.get("animals")),
                       what=" ".join(str(d.get("what") or "").split())[:300],
                       sure=str(d.get("sure") or "low").lower()[:6],
                       ok=True)
            return out
        except ValueError:
            pass
    # no JSON: keep the words, guess nothing
    out["what"] = " ".join(text.split())[:300]
    return out


@dataclass
class Suggestion:
    id: str
    t: float                     # event start (position in the file)
    t_end: float
    peak_t: float
    people: int = 0
    vehicles: int = 0
    animals: int = 0
    what: str = ""
    sure: str = "low"
    ok: bool = True
    state: str = "new"           # new | kept | dropped
    note_id: str = ""
    model: str = ""
    asked: str = ""
    snapshot: str = ""

    @property
    def who(self):
        return [k for k, n in (("person", self.people),
                               ("vehicle", self.vehicles),
                               ("animal", self.animals)) if n > 0]

    def tags(self):
        return [TAG_OF[w] for w in self.who] or ["Nothing"]

    def text(self):
        parts = []
        for k, n in (("person", self.people), ("vehicle", self.vehicles),
                     ("animal", self.animals)):
            if n:
                parts.append("%d %s%s" % (n, k, "" if n == 1 else "s"))
        head = (", ".join(parts) + ". ") if parts else ""
        return (head + self.what).strip() + " (vision model, %s)" % self.sure


class SuggestionBook:
    """<sidecar base>/<video>.suggest.jsonl -- append-only, like the notes
    journal: a 'look' line per answer, 'state' lines for keep / drop."""

    def __init__(self, sidecar):
        self.sc = sidecar
        self.path = Path(sidecar.base) / (sidecar.video.name +
                                          ".suggest.jsonl")
        self._lock = threading.Lock()

    def _append(self, rec):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()

    def all(self):
        by, order = {}, []
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("op") == "look":
                        d = {k: r[k] for k in Suggestion.__dataclass_fields__
                             if k in r}
                        by[r["id"]] = Suggestion(**d)
                        order.append(r["id"])
                    elif r.get("op") == "state" and r.get("id") in by:
                        by[r["id"]].state = r.get("state", "new")
                        by[r["id"]].note_id = r.get("note_id", "")
        except FileNotFoundError:
            return []
        return [by[i] for i in order]

    def looked_at(self):
        return {round(s.peak_t, 1) for s in self.all()}

    def add(self, sug):
        rec = asdict(sug)
        rec["op"] = "look"
        self._append(rec)

    def set_state(self, sid, state, note_id=""):
        self._append({"op": "state", "id": sid, "state": state,
                      "note_id": note_id,
                      "t": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def keep(self, sug, book, author=""):
        """Keep a suggestion: it becomes a real note (tags from what the
        model saw), and is marked kept."""
        nid = book.add(sug.t, sug.text(), tags=sug.tags(), t_end=sug.t_end,
                       author=(author + "+vision").strip("+"),
                       snapshot=sug.snapshot, source="vision:" + sug.id)
        self.set_state(sug.id, "kept", nid)
        return nid

    def drop(self, sug):
        self.set_state(sug.id, "dropped")


def look_at_events(opened, events, ask, *, stop=None, progress=None,
                   model="", max_n=MAX_PER_FILE, dedupe_bits=5):
    """Grab the picture at each motion event's peak, ask the model, record a
    suggestion. Events already looked at are skipped (so it can resume).
    Near-identical pictures (pHash) reuse the earlier answer instead of
    asking again. Worker thread only. -> number of new suggestions."""
    sc = opened.sidecar
    if sc is None:
        raise RuntimeError("this file has no notes folder yet")
    book = SuggestionBook(sc)
    seen = book.looked_at()
    evs = [e for e in events if e.kind == "motion"
           and round(e.peak_t, 1) not in seen][:max_n]
    answers = []                  # (phash, parsed)
    new = 0
    for i, e in enumerate(evs):
        if stop is not None and stop():
            break
        img = thumbs.grab(opened.path, e.peak_t, (LOOK_W, LOOK_H))
        if img is None:
            continue
        ph = thumbs.phash(img)
        hit = next((a for p, a in answers
                    if thumbs.hamming(p, ph) <= dedupe_bits), None)
        if hit is None:
            try:
                reply = ask(message_for(img, where_words(*e.where)))
            except Exception as ex:                      # noqa: BLE001
                log.warning("vision model failed at %.1f s: %s", e.peak_t,
                            ex)
                hit = {"people": 0, "vehicles": 0, "animals": 0,
                       "what": "the model did not answer: %s" % ex,
                       "sure": "low", "ok": False}
            else:
                hit = parse(reply)
            answers.append((ph, hit))
        snap = ""
        try:
            d = sc.thumbs_dir()
            name = "vision_%010.2f.png" % e.peak_t
            thumbs.write_png(d / name, img)
            snap = str((d / name).relative_to(sc.visible)).replace("\\", "/")
        except (OSError, ValueError):
            snap = ""
        sug = Suggestion(uuid.uuid4().hex[:10], e.start, e.end, e.peak_t,
                         hit["people"], hit["vehicles"], hit["animals"],
                         hit["what"], hit["sure"], hit["ok"], model=model,
                         asked=time.strftime("%Y-%m-%d %H:%M:%S"),
                         snapshot=snap)
        book.add(sug)
        new += 1
        if progress is not None:
            progress("looked at %d of %d events" % (i + 1, len(evs)),
                     (i + 1) / max(1, len(evs)))
    log.info("vision: %d new suggestion(s) for %s", new, opened.path.name)
    return new


def who_events(sugs, offset=0.0, include_dropped=False):
    """Suggestions -> Event list of kinds person / vehicle / animal (for the
    lanes and for 'show only people')."""
    from .events import Event
    out = []
    for s in sugs:
        if s.state == "dropped" and not include_dropped:
            continue
        for w in s.who:
            out.append(Event(s.t + offset, s.t_end + offset, w,
                             float({"person": s.people, "vehicle": s.vehicles,
                                    "animal": s.animals}[w]),
                             s.peak_t + offset))
    out.sort(key=lambda e: e.start)
    return out
