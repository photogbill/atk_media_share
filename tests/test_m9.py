"""M9 and the follow-ups: vision suggestions (with a fake model), the
person lanes, Watchstander import, range notes across chunks, export across
chunks, the notes index, dewarp in the player's reader thread."""
import json
import shutil
import time
import unittest
from pathlib import Path

from atkmedia import (activity, events, export, ffbin, identity, notes,
                      timefmt, vision)
from atkmedia import track as track_mod
from atkmedia.service import MediaService
from atkmedia.testing import make_clips as mc
from tests._common import clips, have_ffmpeg, scratch

COUNTER = {"kind": "rect", "x": 0.0, "y": 0.0, "w": 0.55, "h": 0.07}


class ParseTests(unittest.TestCase):
    def test_parse_json_and_prose(self):
        d = vision.parse('<think>hm</think> Sure: {"people": 1, "vehicles": '
                         '"0", "animals": 0, "what": "A man  walks.", '
                         '"sure": "high"} ok')
        self.assertEqual((d["people"], d["vehicles"], d["ok"]), (1, 0, True))
        self.assertEqual(d["what"], "A man walks.")
        d = vision.parse("I see a fox near the fence.")
        self.assertFalse(d["ok"])
        self.assertEqual(d["people"], 0)


def _case(name):
    d = scratch(name)
    folder = d / "case"
    folder.mkdir()
    shutil.copy(clips() / "night.mkv", folder / "night.mkv")
    svc = MediaService(d / "data", analyst="WD")
    src = svc.sources.add_folder(folder)
    return d, folder, svc, src


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class VisionTests(unittest.TestCase):
    def test_suggestions_keep_drop_and_lanes(self):
        d, folder, svc, src = _case("m9v")
        v = folder / "night.mkv"
        o = svc.open_file(v, src)
        activity.run(v, o.sidecar.activity, info=o.info)
        o.reload_caches()
        p = events.Params(ignore=[COUNTER])
        evs = o.events(p, ("motion",))
        asked = []

        def fake(messages):
            asked.append(messages)
            img = messages[0]["content"][1]["image_url"]["url"]
            assert img.startswith("data:image/png;base64,")
            return '{"people": 1, "vehicles": 0, "animals": 0, ' \
                   '"what": "someone crosses the yard", "sure": "medium"}'
        n = vision.look_at_events(o, evs, fake)
        self.assertEqual(n, 1)
        self.assertEqual(len(asked), 1)
        self.assertEqual(vision.look_at_events(o, evs, fake), 0)   # resumes
        o.reload_caches()
        s = o.suggestions[0]
        self.assertEqual(s.who, ["person"])
        who = o.events(p, ("person",))
        self.assertEqual([e.kind for e in who], ["person"])
        self.assertLessEqual(abs(who[0].start - mc.BOX_T0), 0.5)
        book = vision.SuggestionBook(o.sidecar)
        nid = book.keep(s, o.book, author="WD")
        n0 = [x for x in o.book.notes() if x.id == nid][0]
        self.assertEqual(n0.tags, ["Person"])
        self.assertIn("vision model", n0.text)
        self.assertEqual(book.all()[0].state, "kept")
        self.assertTrue((o.sidecar.visible / s.snapshot).is_file())


class WatchTests(unittest.TestCase):
    def test_watch_entries_become_notes_once(self):
        d = scratch("m9w")
        v = d / "cam01__20261217_230000.mkv"
        v.write_bytes(b"x")
        from atkmedia import paths, sidecar
        sidecar.forget_writable_cache()
        sc = sidecar.SidecarStore(paths.DataPaths(d / "data")).locate(v)
        b = notes.NoteBook(sc, video_name=v.name, duration=300.0,
                           start_epoch=1000.0)
        ents = [{"entry_id": "a1", "ts": 1100.0, "kind": "motion",
                 "text": "person at the gate", "camera_id": "cam01"},
                {"entry_id": "a2", "ts": 5000.0, "kind": "hit", "text": "x"}]
        self.assertEqual(notes.import_watch(b, ents, 1000.0, 300.0), 1)
        self.assertEqual(notes.import_watch(b, ents, 1000.0, 300.0), 0)
        n = b.notes()[0]
        self.assertEqual((n.t, n.tags), (100.0, ["Watchstander",
                                                 "Watch motion"]))


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class ReelFollowUpTests(unittest.TestCase):
    def setUp(self):
        root = scratch("m9r") / "recordings"
        self.cam = root / "B" / mc.CHUNK_CAM
        self.cam.mkdir(parents=True)
        for p in (clips() / "chunks").iterdir():
            shutil.copy(p, self.cam / p.name)
        self.svc = MediaService(scratch("m9rdata"),
                                segment_seconds=mc.CHUNK_S, analyst="WD")
        self.svc.sources.set_discovered(cameras_root=root)
        self.src = self.svc.sources.by_kind("cameras")[0]
        _n, items = self.svc.browse(self.src, self.cam)
        self.reel = [i for i in items if i.kind == "reel"][0].reel
        opened = [self.svc.open_file(c.path, self.src, c.start,
                                     hash_now=False)
                  for c in self.reel.chunks]
        self.tr = track_mod.Track.for_reel(self.reel, opened)

    def test_range_note_runs_on_into_the_next_chunk(self):
        tr = self.tr
        idx, pos = tr.locate(15.0)                 # chunk 0, 15 s in
        o = tr.segments[idx].opened
        o.book.add(pos, "walks out of shot", tags=["Person"],
                   t_end=pos + 10.0, author="WD")  # ends 5 s into chunk 1
        srt0 = notes.parse_srt_strict(o.sidecar.srt.read_text("utf-8"))
        self.assertLessEqual(srt0[0][1], o.duration + 1e-3)
        self.assertIn("(continues)", srt0[0][2])
        self.assertIn("runs on into the next file",
                      o.sidecar.md.read_text("utf-8"))
        self.assertEqual(self.svc.update_reel_carry(tr), 1)
        o1 = tr.segments[1].opened
        srt1 = notes.parse_srt_strict(o1.sidecar.srt.read_text("utf-8"))
        self.assertEqual(len(srt1), 1)
        self.assertAlmostEqual(srt1[0][0], 0.0, delta=0.1)
        self.assertAlmostEqual(srt1[0][1], 5.0, delta=0.2)
        self.assertIn("(continued)", srt1[0][2])
        self.assertEqual(self.svc.update_reel_carry(tr), 0)     # idempotent
        o1.book.add(1.0, "x")                      # a rewrite keeps the carry
        self.assertIn("(continued)", o1.sidecar.srt.read_text("utf-8"))

    def test_export_across_chunks_and_the_gap(self):
        tr = self.tr
        parts = []
        a, b = 15.0, 68.0                          # chunk 0 .. across the gap
        for s in tr.segments:
            lo, hi = max(a, s.offset), min(b, s.end)
            if hi > lo:
                parts.append((s.opened.path, lo - s.offset, hi - s.offset))
        self.assertEqual(len(parts), 3)
        gaps = [(tr.wall(g[0]), tr.wall(g[1])) for g in tr.gaps]
        out_dir = scratch("m9x")
        out, rec = export.export_range(parts, out_dir, gaps=gaps,
                                       custody_file=out_dir / "c.jsonl")
        info = ffbin.probe(out)
        want = sum(p[2] - p[1] for p in parts)
        self.assertGreater(info.duration, want - 2.5)
        self.assertLess(info.duration, want + 3.0)
        self.assertEqual(len(rec["sources"]), 3)
        self.assertEqual(len(rec["gaps_not_in_the_clip"]), 1)
        for c in self.reel.chunks:                  # D8
            self.assertTrue(Path(c.path).is_file())


class IndexTests(unittest.TestCase):
    def test_notes_search_reads_the_index_not_the_folders(self):
        d = scratch("m9i")
        folder = d / "case"
        folder.mkdir()
        v = folder / "a.mkv"
        v.write_bytes(b"x")
        svc = MediaService(d / "data")
        src = svc.sources.add_folder(folder)
        from atkmedia import sidecar
        sidecar.forget_writable_cache()
        sc = svc.store.locate(v)
        b = notes.NoteBook(sc, video_name="a.mkv")
        b.on_change = lambda s: svc.register_notes(s, src.id)
        b.add(3.0, "van with no lights")
        hits = svc.all_notes(query="van")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0].id, src.id)
        # a journal the index does not know is found only by a rescan
        v2 = folder / "sub"
        v2.mkdir()
        (v2 / "b.mkv").write_bytes(b"x")
        b2 = notes.NoteBook(svc.store.locate(v2 / "b.mkv"),
                            video_name="b.mkv")
        b2.add(1.0, "van again")
        self.assertEqual(len(svc.all_notes(query="van")), 1)
        self.assertEqual(len(svc.all_notes(query="van", rescan=True)), 2)


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class DewarpTests(unittest.TestCase):
    def test_transform_runs_in_the_reader(self):
        from atkmedia.player import PlayerEngine
        from atkmedia.player.dewarp import Dewarper
        dw = Dewarper()
        p = clips() / "night.mkv"
        e = PlayerEngine(p, ffbin.probe(p), box=(0, 0), hw="off",
                         transform=lambda img: dw.apply(img, "wall180")
                         if dw.apply(img, "wall180") is not None else img)
        e.open(5.0, audio=False)
        f = e.wait_first_frame(10)
        e.close()
        self.assertIsNotNone(f)
        self.assertEqual(len(f.data), f.width * f.height * 3)


if __name__ == "__main__":
    unittest.main()


class LaneTests(unittest.TestCase):
    def test_model_jobs_run_one_at_a_time(self):
        from atkmedia.jobs import JobQueue
        from atkmedia.paths import DataPaths
        live, worst, done = [0], [0], []

        def runner(job, progress, stop):
            live[0] += 1
            worst[0] = max(worst[0], live[0])
            time.sleep(0.3)
            live[0] -= 1
        q = JobQueue(DataPaths(scratch("m9q")), lambda j: None,
                     runners={"vision": runner, "transcribe": runner},
                     finished=done.append)
        try:
            q.add("a.mkv", "vision")
            q.add("b.mkv", "transcribe")
            q.add("c.mkv", "vision")
            end = time.monotonic() + 10
            while len(done) < 3 and time.monotonic() < end:
                time.sleep(0.05)
        finally:
            q.shutdown()
        self.assertEqual(len(done), 3)
        self.assertEqual(worst[0], 1)          # Whisper and vision never overlap
        self.assertTrue(all(j.status == "done" for j in done))
