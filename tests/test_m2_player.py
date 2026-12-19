import unittest

from atkmedia import ffbin
from atkmedia.player import PlayerEngine
from atkmedia.testing import make_clips as mc
from atkmedia.testing.bench import read_counter
from tests._common import clips, have_ffmpeg


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class PlayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = clips()

    def _open(self, name, t, **kw):
        info = ffbin.probe(self.d / name)
        e = PlayerEngine(self.d / name, info, box=(0, 0), hw="off")
        e.open(t, **kw)
        return info, e

    def test_seek_lands_within_one_frame(self):
        for t in (7.0, 23.4, 51.2):
            info, e = self._open("night.mkv", t, audio=False)
            f = e.wait_first_frame(10)
            e.close()
            self.assertIsNotNone(f)
            n = read_counter(f.array())
            true_t = n / float(mc.FPS)
            self.assertLessEqual(abs(true_t - t), 1.0 / mc.FPS + 1e-3,
                                 "asked %.2f, frame %d is %.3f" % (t, n,
                                                                   true_t))

    def test_no_audio_plays(self):
        info, e = self._open("noaudio.mkv", 1.0)
        self.assertFalse(info.has_audio)
        f = e.wait_first_frame(10)
        e.close()
        self.assertIsNotNone(f)

    def test_truncated_plays_to_its_end_and_says_so(self):
        info, e = self._open("truncated.mkv", 0.0, audio=False)
        import time
        end = time.monotonic() + 30
        last = None
        while time.monotonic() < end and not e.ended:
            fr = e.take_frame_for(1e9)
            if fr is not None:
                last = fr
            else:
                time.sleep(0.005)
        e.close()
        self.assertTrue(e.ended)
        self.assertIsNotNone(last)
        self.assertLess(last.pts, mc.DUR - 2)
        if info.duration and info.duration > last.pts + 2:
            self.assertIn("ends early", e.end_reason)

    def test_fast_seek_is_a_keyframe_at_or_before(self):
        info, e = self._open("night.mkv", 23.4, fast=True, audio=False)
        f = e.wait_first_frame(10)
        e.close()
        self.assertLessEqual(f.pts, 23.4 + 1e-3)
        self.assertGreater(f.pts, 23.4 - 2.1)


if __name__ == "__main__":
    unittest.main()
