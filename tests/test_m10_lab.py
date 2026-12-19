"""M10 (the Lab): faces at event peaks with a fake detector and a fake
clustering, the face lane and group filter, the audio lab summary (faint
sounds, HARK voices, Voice Print leads) and the restored-track override."""
import json
import unittest

import numpy as np

from atkmedia import activity, audiolab, events, facelane
from atkmedia import track as track_mod
from atkmedia.player import engine as peng
from tests._common import have_ffmpeg
from tests.test_m9 import COUNTER, _case


class LabelTests(unittest.TestCase):
    def test_ordinals_and_order(self):
        self.assertEqual([facelane.ordinal(i) for i in (0, 25, 26, 27)],
                         ["A", "Z", "AA", "AB"])
        when = {0: 5.0, 1: 1.0, 2: 9.0, 3: 3.0, 4: 2.0}.get
        labels, order = facelane.label_groups([[0, 2], [1, 3], [4]], when)
        self.assertEqual(labels[1], "Face group A")     # first seen
        self.assertEqual(labels[0], "Face group B")
        self.assertEqual(labels[4], "Seen once 1")
        self.assertEqual(order[0], ("Face group A", [1, 3]))


class AudioLabTests(unittest.TestCase):
    def test_summary_to_events(self):
        d = {"audio_offset": 0.5,
             "faint": audiolab.faint_from({"faint": {"events": [
                 {"start_s": 1.0, "end_s": 1.5, "faint": True,
                  "broadband_snr_db": -3.2, "f_lo": 300, "f_hi": 900},
                 {"start_s": 4.0, "end_s": 4.5, "faint": False}]}}),
             "hark": {"segments": [
                 {"start_s": 2.0, "end_s": 3.0, "status": "detected",
                  "f0_median_hz": 140.0, "machine": False},
                 {"start_s": 5.0, "end_s": 6.0, "status": "possible"},
                 {"start_s": 7.0, "end_s": 9.0, "status": "detected",
                  "machine": True},
                 {"start_s": 9.5, "end_s": 9.9, "status": "below"}]},
             "voiceprint": {"segments": [{"start": 2.0, "end": 3.0,
                                          "best": "p1", "best_name": "Ann",
                                          "best_score": 0.61}]}}
        f = audiolab.faint_events(d, offset=10.0)
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f[0].start, 11.5)
        self.assertEqual(d["faint"][0]["lo_hz"], 300)
        v = audiolab.voice_events(d)
        self.assertEqual([e.label.split(" ")[0] for e in v],
                         ["detected", "possible"])       # no machine/below
        self.assertIn("140 Hz", v[0].label)
        self.assertEqual(len(audiolab.voice_events(d, include_machines=True)),
                         3)
        p = audiolab.vprint_events(d)
        self.assertIn("Ann", p[0].label)
        self.assertIn("lead", p[0].label)

    def test_take_audio_is_a_stream_copy(self):
        argv = audiolab.take_audio_argv("in.mkv", "out.mka")
        self.assertIn("copy", argv)
        self.assertIn("0:a:0", argv)
        self.assertEqual(argv[-1], "out.mka")


class FilterTests(unittest.TestCase):
    def test_label_filter(self):
        E = events.Event
        evs = [E(1, 2, "face", 1, 1.5, label="Face group A"),
               E(5, 6, "face", 1, 5.5, label="Face group B"),
               E(8, 9, "motion", 1, 8.5)]
        lab = {"face": {"Face group B"}}
        e = track_mod.next_event(evs, 0.0, {"face", "motion"}, labels=lab)
        self.assertEqual(e.label, "Face group B")
        plan = track_mod.activity_plan(evs, {"face"}, pad=0.0, labels=lab)
        self.assertEqual(plan, [[5, 6]])


class OverrideTests(unittest.TestCase):
    def test_restored_track_replaces_the_sound(self):
        class Info:
            width, height, has_audio, duration = 64, 36, True, 10.0
        eng = peng.PlayerEngine("v.mkv", Info())
        self.assertIsNone(eng.audio_override)
        eng.audio_override = ("restored.wav", 0.5)
        argv = peng.audio_argv("ffmpeg", eng.audio_override[0],
                               max(0.0, 3.0 - eng.audio_override[1]))
        self.assertIn("restored.wav", argv)
        self.assertIn("2.5000", argv)


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class FacesTests(unittest.TestCase):
    def test_find_resume_group_and_lane(self):
        d, folder, svc, src = _case("m10f")
        v = folder / "night.mkv"
        o = svc.open_file(v, src)
        activity.run(v, o.sidecar.activity, info=o.info)
        o.reload_caches()
        p = events.Params(ignore=[COUNTER])
        evs = o.events(p, ("motion",))
        self.assertTrue(evs)
        # a second (made-up) peak so two sightings can form a group
        evs = evs + [events.Event(30.0, 31.0, "motion", 1.0, 30.5)]
        calls = []

        def detect(img):
            calls.append(img.shape)
            # two faces, one a near twin of the first (kept once)
            v1 = list(np.ones(16) / 4.0)
            v2 = list(np.ones(16) / 4.0 + 0.001)
            return [{"score": 0.9, "box": (10, 10, 60, 60), "vector": v1,
                     "crop": b"\x89PNG fake"},
                    {"score": 0.8, "box": (12, 10, 60, 60), "vector": v2,
                     "crop": b""},
                    {"score": 0.4, "box": (0, 0, 20, 20), "vector": ()}]
        n = facelane.find_faces(o, evs, detect)
        self.assertEqual(n, len(evs))               # one per event peak
        self.assertEqual(len(calls), 3 * len(evs))  # peak and +/-0.5 s
        self.assertEqual(calls[0][1], o.info.width)  # its own size
        again = facelane.find_faces(o, evs, detect)
        self.assertEqual(again, 0)                  # resumes: nothing new
        o.reload_caches()
        self.assertEqual(len(o.faces), n)
        self.assertTrue(o.faces[0].crop.endswith(".png"))

        def cluster(sightings):
            return [list(range(len(sightings)))]
        out, nf, nfaces = facelane.group_scope(
            [(o, "cam01")], cluster, svc.paths.root, "player: test",
            "CAVEAT")
        self.assertEqual(out["groups"][0]["label"], "Face group A")
        self.assertEqual(out["caveat"], "CAVEAT")
        self.assertEqual(facelane.load_scope(svc.paths.root,
                                             "player: test")["groups"][0]
                         ["members"][0]["camera"], "cam01")
        o.reload_caches()
        self.assertTrue(all(f.group == "Face group A" for f in o.faces))
        fe = o.events(p, ("face",))
        self.assertEqual(len(fe), n)
        self.assertEqual(fe[0].label, "Face group A")
        g = json.loads(o.sidecar.facegroups.read_text())
        self.assertIn("never an identification", g["caveat"])


if __name__ == "__main__":
    unittest.main()
