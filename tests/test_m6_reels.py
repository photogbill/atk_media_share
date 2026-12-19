import unittest
from pathlib import Path

from atkmedia import ffbin, paths, reels, sources, timefmt
from atkmedia.service import MediaService
from atkmedia.testing import make_clips as mc
from tests._common import clips, have_ffmpeg, scratch


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class ReelTests(unittest.TestCase):
    def setUp(self):
        import shutil
        self.root = scratch("m6") / "recordings"
        cam = self.root / "Building A" / mc.CHUNK_CAM
        cam.mkdir(parents=True)
        for p in (clips() / "chunks").iterdir():
            shutil.copy(p, cam / p.name)
        # a clip and a live backup beside the chunks
        shutil.copy(clips() / "noaudio.mkv",
                    cam / ("%s__20261217_230010__clip_10s.mkv" %
                           mc.CHUNK_CAM))
        self.cam = cam
        self.svc = MediaService(scratch("m6data"), segment_seconds=mc.CHUNK_S)
        self.svc.sources.set_discovered(cameras_root=self.root)
        self.src = self.svc.sources.by_kind("cameras")[0]

    def test_one_gap_at_the_right_clock_time(self):
        nodes, items = self.svc.browse(self.src, self.cam)
        reel_items = [i for i in items if i.kind == "reel"]
        clips_ = [i for i in items if i.group == "Clips & backups"]
        self.assertEqual(len(reel_items), 1)
        self.assertEqual(len(clips_), 1)
        r = reel_items[0].reel
        self.assertEqual(len(r.chunks), mc.CHUNK_COUNT - 1)
        self.assertEqual(len(r.gaps), 1)
        t0 = timefmt.stamp_epoch(mc.CHUNK_START)
        g = r.gaps[0]
        self.assertAlmostEqual(g.start, t0 + mc.CHUNK_MISSING * mc.CHUNK_S,
                               delta=0.5)
        self.assertAlmostEqual(g.end, t0 + (mc.CHUNK_MISSING + 1) *
                               mc.CHUNK_S, delta=0.5)
        self.assertIn("gap: no recording", g.words())

    def test_event_inside_chunk_3_at_the_right_clock_time(self):
        from atkmedia import activity, events
        _n, items = self.svc.browse(self.src, self.cam)
        r = [i for i in items if i.kind == "reel"][0].reel
        t0 = timefmt.stamp_epoch(mc.CHUNK_START)
        want = t0 + mc.CHUNK_EVENT_IN * mc.CHUNK_S + mc.CHUNK_EVENT[0]
        found = []
        for c in r.chunks:
            out = Path(str(c.path) + ".test.activity")
            activity.run(c.path, out, info=ffbin.probe(c.path))
            a = activity.load(out)
            p = events.Params(ignore=[{"kind": "rect", "x": 0, "y": 0,
                                       "w": 0.55, "h": 0.07}])
            for e in events.find(a, p):
                if e.kind == "motion":
                    found.append(c.start + e.start)
        self.assertEqual(len(found), 1, found)
        self.assertLessEqual(abs(found[0] - want), 0.5)
        i, off = r.locate(want)
        self.assertEqual(Path(r.chunks[i].path).name,
                         mc.chunk_name(mc.CHUNK_EVENT_IN))

    def test_log_breaks_are_gaps_too(self):
        import json
        import time
        t0 = timefmt.stamp_epoch(mc.CHUNK_START)
        f = lambda e: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e))
        (self.cam / ("%s__recording_log.jsonl" % mc.CHUNK_CAM)).write_text(
            json.dumps({"event": "gap", "from": f(t0 + 65), "to": f(t0 + 70),
                        "reason": "camera dropped"}) + "\n", "utf-8")
        _n, items = self.svc.browse(self.src, self.cam)
        r = [i for i in items if i.kind == "reel"][0].reel
        self.assertEqual(len(r.gaps), 2)
        self.assertIn("camera dropped", r.gaps[1].words())


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class DigestTests(unittest.TestCase):
    def test_notes_go_to_their_chunk_and_the_night_digest(self):
        import shutil
        from atkmedia import track as track_mod
        from atkmedia.service import write_day_digest
        root = scratch("m6d") / "recordings"
        cam = root / "B" / mc.CHUNK_CAM
        cam.mkdir(parents=True)
        for p in (clips() / "chunks").iterdir():
            shutil.copy(p, cam / p.name)
        svc = MediaService(scratch("m6ddata"), segment_seconds=mc.CHUNK_S,
                           analyst="WD")
        svc.sources.set_discovered(cameras_root=root)
        src = svc.sources.by_kind("cameras")[0]
        _n, items = svc.browse(src, cam)
        reel = [i for i in items if i.kind == "reel"][0].reel
        opened = [svc.open_file(c.path, src, c.start, hash_now=False)
                  for c in reel.chunks]
        tr = track_mod.Track.for_reel(reel, opened)
        T = 60.0 + 8.5                      # inside the chunk after the gap
        idx, pos = tr.locate(T)
        tr.segments[idx].opened.book.add(pos, "box", tags=["Person"],
                                         author="WD", wall=tr.wall(T))
        chunk_md = Path(tr.segments[idx].opened.sidecar.md)
        self.assertTrue(chunk_md.is_file())
        self.assertIn(mc.chunk_name(mc.CHUNK_EVENT_IN).replace(".mkv", ""),
                      chunk_md.name)
        out = write_day_digest(tr)
        text = out.read_text("utf-8")
        self.assertIn("[Person] box", text)
        self.assertIn(timefmt.wall(tr.wall(T)), text)
        self.assertTrue(out.name.startswith(mc.CHUNK_CAM + "__"))
