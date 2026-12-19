import unittest

from atkmedia import activity, events, ffbin
from atkmedia.testing import make_clips as mc
from tests._common import clips, have_ffmpeg, scratch

#: the burnt-in frame counter changes every frame -- it IS movement, so the
#: known-answer tests ignore it with a zone (which is what zones are for)
COUNTER = {"kind": "rect", "x": 0.0, "y": 0.0, "w": 0.55, "h": 0.07}


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class ActivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = clips()
        out = scratch("m3")
        cls.cache = out / "night.activity"
        cls.foot = activity.run(d / "night.mkv", cls.cache,
                                info=ffbin.probe(d / "night.mkv"))
        cls.act = activity.load(cls.cache)

    def params(self, **kw):
        return events.Params(ignore=[COUNTER], **kw)

    def test_crossing_found_within_half_a_second(self):
        mot = [e for e in events.find(self.act, self.params())
               if e.kind == "motion"]
        self.assertEqual(len(mot), 1, mot)
        self.assertLessEqual(abs(mot[0].start - mc.BOX_T0), 0.5)
        self.assertLessEqual(abs(mot[0].end - mc.BOX_T1), 0.5)

    def test_light_jump_is_light_not_motion(self):
        evs = events.find(self.act, self.params())
        light = [e for e in evs if e.kind == "light"]
        self.assertEqual(len(light), 1)
        self.assertLessEqual(abs(light[0].start - mc.LIGHT_T), 0.5)
        self.assertFalse([e for e in evs if e.kind == "motion" and
                          e.start <= mc.LIGHT_T + 2 and
                          e.end >= mc.LIGHT_T - 0.5])

    def test_noisy_empty_stretch_has_no_events(self):
        evs = events.find(self.act, self.params())
        for e in evs:
            self.assertTrue(mc.BOX_T0 - 0.5 <= e.start <= mc.BOX_T1 or
                            abs(e.start - mc.LIGHT_T) < 1.0, e)

    def test_slider_changes_events_without_decoding(self):
        import atkmedia.ffbin as fb
        calls = []
        orig = fb.Child

        def spy(*a, **kw):
            calls.append(a)
            return orig(*a, **kw)
        fb.Child = spy
        try:
            n_default = len(events.find(self.act, self.params()))
            n_huge_blob = len(events.find(self.act, self.params(
                min_blob=30)))
            n_no_zone = len([e for e in events.find(self.act,
                                                    events.Params())])
        finally:
            fb.Child = orig
        self.assertEqual(calls, [])
        self.assertNotEqual(n_default, n_huge_blob)
        self.assertEqual(n_huge_blob, 1)          # only the light remains
        self.assertGreaterEqual(n_no_zone, 1)

    def test_cache_is_small_and_honest(self):
        size = self.cache.stat().st_size
        video = (clips() / "night.mkv").stat().st_size
        self.assertLess(size, video * 0.05)
        rng = self.act.analysed_ranges()
        self.assertTrue(rng and rng[0][0] < 0.5 and rng[-1][1] > 59)

    def test_bins_keep_a_brief_tick(self):
        m, _l, _x, _y = events.scores(self.act, self.params())
        mx, cov = events.bins(m, self.act.t, 0, 8 * 3600, 800,
                              self.act.step)
        self.assertGreater(mx.max(), 0)            # one event on 8 h view


if __name__ == "__main__":
    unittest.main()
