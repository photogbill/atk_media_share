import json
import unittest

from atkmedia import notes, paths, sidecar
from tests._common import scratch


def book(tmp, name="v.mkv"):
    v = tmp / name
    v.write_bytes(b"video")
    sidecar.forget_writable_cache()
    sc = sidecar.SidecarStore(paths.DataPaths(tmp / "data")).locate(v)
    return v, notes.NoteBook(sc, video_name=name, sha_fn=lambda: "ab" * 32,
                             duration=300.0, start_epoch=1_766_000_000,
                             source_label="Folder")


class NotesTests(unittest.TestCase):
    def test_round_trip(self):
        d = scratch("notes1")
        v, b = book(d)
        a = b.add(754.0, "Someone at the rear door, about 40 s.",
                  tags=["Person"], author="WD")
        r = b.add(30.0, "Van, lights off", tags=["Vehicle"], t_end=71.5,
                  author="WD")
        b.edit(a, author="WD", text="Someone at the rear door, 40 s.")
        x = b.add(100.0, "oops", author="WD")
        b.delete(x, author="WD")
        ns = b.notes()
        self.assertEqual([n.id for n in ns], [r, a])
        self.assertEqual(ns[1].text, "Someone at the rear door, 40 s.")
        self.assertEqual(ns[0].t_end, 71.5)
        md = b.sc.md.read_text("utf-8")
        self.assertIn("- **00:12:34** · ", md)
        self.assertIn("[Person] Someone at the rear door, 40 s. - WD", md)
        self.assertIn("**00:00:30 - 00:01:11**", md)
        self.assertEqual(v.read_bytes(), b"video")

    def test_regenerates_byte_identically(self):
        d = scratch("notes2")
        v, b = book(d)
        b.add(10, "a", tags=["Door"], author="WD")
        b.add(10, "same time", author="WD")
        b.add(12, "close", author="WD")
        md1, srt1 = b.sc.md.read_bytes(), b.sc.srt.read_bytes()
        b.regenerate()
        self.assertEqual(md1, b.sc.md.read_bytes())
        self.assertEqual(srt1, b.sc.srt.read_bytes())

    def test_srt_is_strictly_valid_and_drops_nothing(self):
        d = scratch("notes3")
        v, b = book(d)
        for t in (5, 5, 7, 300, 2):
            b.add(t, "n%s" % t, author="WD")
        cues = notes.parse_srt_strict(b.sc.srt.read_text("utf-8"))
        self.assertEqual(len(cues), 5)
        self.assertTrue(all(a < c for a, c, _ in cues))

    def test_crash_between_append_and_rewrite_recovers(self):
        d = scratch("notes4")
        v, b = book(d)
        b.add(10, "first", author="WD")
        b.journal.add(20, "after the crash", author="WD")   # no rewrite
        self.assertNotIn("after the crash", b.sc.md.read_text("utf-8"))
        self.assertTrue(b.recover())
        self.assertIn("after the crash", b.sc.md.read_text("utf-8"))
        self.assertFalse(b.recover())

    def test_markers_import_once(self):
        d = scratch("notes5")
        v, b = book(d, "cam01__20261217_230000.mkv")
        recs = [{"t": "2026-12-17 23:02:05", "event": "marker",
                 "note": "boss: check this", "file": v.name,
                 "offset_s": 125.0},
                {"event": "marker", "file": "other.mkv", "offset_s": 3},
                {"event": "gap", "from": "x", "to": "y"}]
        self.assertEqual(notes.import_markers(b, recs, v.name, 0.0), 1)
        self.assertEqual(notes.import_markers(b, recs, v.name, 0.0), 0)
        n = b.notes()[0]
        self.assertEqual((n.t, n.tags), (125.0, ["Wall marker"]))
        b.delete(n.id)
        self.assertEqual(notes.import_markers(b, recs, v.name, 0.0), 0)

    def test_notes_srt_never_clashes_with_captions(self):
        d = scratch("notes6")
        v, b = book(d, "cam01__20261217_230000.mkv")
        b.add(1, "x")
        self.assertTrue(b.sc.srt.name.endswith(".notes.srt"))
        self.assertNotIn(".subtitles.srt", b.sc.srt.name)


if __name__ == "__main__":
    unittest.main()
