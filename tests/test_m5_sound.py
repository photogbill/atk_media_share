import unittest

from atkmedia import ffbin, sound
from atkmedia.testing import make_clips as mc
from tests._common import clips, have_ffmpeg, scratch


@unittest.skipUnless(have_ffmpeg(), "ffmpeg not found")
class SoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = clips()
        out = scratch("m5")
        sound.run(d / "night.mkv", out / "n.sound",
                  info=ffbin.probe(d / "night.mkv"))
        sound.run(d / "noaudio.mkv", out / "q.sound",
                  info=ffbin.probe(d / "noaudio.mkv"))
        cls.snd = sound.load(out / "n.sound")
        cls.none = sound.load(out / "q.sound")

    def test_tone_bursts_found_within_a_fifth_of_a_second(self):
        evs = sound.find_events(self.snd)
        self.assertEqual(len(evs), len(mc.TONES), evs)
        for e, (a, b) in zip(evs, mc.TONES):
            self.assertLessEqual(abs(e.start - a), 0.2)
            self.assertLessEqual(abs(e.end - b), 0.2)

    def test_silent_stretch_has_no_events(self):
        a, b = mc.SILENCE
        for e in sound.find_events(self.snd):
            self.assertFalse(a - 0.5 <= e.start <= b + 1.0, e)

    def test_no_audio_is_labelled(self):
        self.assertFalse(self.none.has_audio)
        self.assertEqual(sound.find_events(self.none), [])


if __name__ == "__main__":
    unittest.main()
