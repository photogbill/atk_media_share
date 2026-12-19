import json
import shutil
import time
import unittest
from pathlib import Path

from atkmedia import export, ffbin, identity, notes, review
from atkmedia.jobs import JobQueue
from atkmedia.service import MediaService
from tests._common import clips, have_ffmpeg, scratch


def wait(pred, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class ServiceQueueTests(unittest.TestCase):
    def setUp(self):
        self.d = scratch("m8")
        self.folder = self.d / "case14"
        self.folder.mkdir()
        shutil.copy(clips() / "night.mkv", self.folder / "night.mkv")
        self.video = self.folder / "night.mkv"
        self.before = identity.sha256_of(self.video)
        self.svc = MediaService(self.d / "data", analyst="WD")
        self.src = self.svc.sources.add_folder(self.folder)

    def tearDown(self):
        # D8: the original video is never modified
        self.assertEqual(identity.sha256_of(self.video), self.before)

    def test_queue_runs_a_job_in_its_own_process(self):
        done = []
        q = JobQueue(self.svc.paths, lambda j: self.svc.job_spec(j.video),
                     finished=done.append)
        try:
            j = q.add(self.video, duration=60)
            self.assertTrue(wait(lambda: done, 90), "job did not finish")
            self.assertEqual(done[0].status, "done", done[0].error)
            o = self.svc.open_file(self.video, self.src)
            self.assertTrue(o.analysed())
            self.assertTrue(o.sound is not None and o.sound.has_audio)
            s = self.svc.summary(str(self.video))
            self.assertTrue(s["analysed"])
        finally:
            q.shutdown()

    def test_stop_all_kills_running_jobs(self):
        done = []
        q = JobQueue(self.svc.paths, lambda j: self.svc.job_spec(j.video),
                     finished=done.append)
        try:
            j = q.add(self.video, mode="thorough", duration=60)
            self.assertTrue(wait(lambda: j.status == "running", 20))
            time.sleep(0.3)
            q.stop_all()
            self.assertTrue(wait(lambda: done, 20))
            self.assertIn(done[0].status, ("stopped", "done"))
            self.assertEqual(q.running(), [])
        finally:
            q.shutdown()

    def test_export_clip_with_custody(self):
        out_dir = self.d / "exports"
        cust = out_dir / "custody.jsonl"
        out, rec = export.export_clip(self.video, 20.0, 25.0, out_dir,
                                      custody_file=cust, actor="WD")
        self.assertTrue(out.is_file())
        self.assertEqual(rec["source_sha256"], self.before)
        info = ffbin.probe(out)
        self.assertGreater(info.duration, 4.0)
        line = json.loads(cust.read_text("utf-8").splitlines()[-1])
        self.assertEqual(line["output_sha256"], identity.sha256_of(out))
        self.assertIn("keyframe", line["method"])

    def test_report_and_review_state(self):
        o = self.svc.open_file(self.video, self.src)
        o.book.add(21.0, "box crossing", tags=["Person"], author="WD")
        self.svc.save_watched(o, 0, 30)
        self.svc.save_watched(o, 29.8, 45)
        self.assertEqual(review.state_words(o.meta, 60), "75% watched")
        self.svc.mark_reviewed(o)
        self.assertEqual(review.state_words(o.meta, 60), "reviewed")
        rep = export.report_md("Night of 17 Dec", [{
            "heading": "night.mkv", "notes": o.book.notes(),
            "start_epoch": o.start_epoch,
            "snapshots_rel_to": o.sidecar.visible}], self.d / "r.md")
        self.assertIn("box crossing", rep.read_text("utf-8"))
        hits = self.svc.all_notes(query="crossing")
        self.assertEqual(len(hits), 1)


if __name__ == "__main__":
    unittest.main()
