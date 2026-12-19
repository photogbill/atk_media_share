import unittest

import numpy as np

from atkmedia import activity, events, zones


class ZoneTests(unittest.TestCase):
    def test_rect_and_poly_masks(self):
        m = zones.cells_for([{"kind": "rect", "x": 0, "y": 0, "w": .5,
                              "h": .5}])
        self.assertEqual(int(m.sum()), 256)
        p = zones.cells_for([{"kind": "poly", "points": [[0, 0], [1, 0],
                                                         [0, 1]]}])
        self.assertTrue(250 < int(p.sum()) < 560)

    def _fake(self):
        n = 40
        lv = np.zeros((n, 32, 32), np.uint8)
        lv[5:15, 2:4, 2:4] = 3          # something moving all night, corner
        lv[20:22, 20:22, 20:22] = 3     # one real event, middle
        lv[33, 10, 10] = 3              # one brief, tiny blob
        sc = np.zeros((n, len(activity.COLS)), np.float32)
        return activity.Activity({"step": 0.25}, {}, np.arange(n) * 0.25, sc,
                                 np.stack([activity.pack_levels(x)
                                           for x in lv]), True)

    def test_ignore_zone_removes_its_events_instantly(self):
        a = self._fake()
        p = events.Params(min_blob=1, merge_gap=0)
        self.assertEqual(len([e for e in events.find(a, p)]), 3)
        p.ignore = [{"kind": "rect", "x": 0, "y": 0, "w": 0.2, "h": 0.2}]
        evs = events.find(a, p)
        self.assertEqual(len(evs), 2)
        p.watch = [{"kind": "rect", "x": 0.5, "y": 0.5, "w": 0.3, "h": 0.3}]
        self.assertEqual(len(events.find(a, p)), 1)

    def test_heat_map_shows_the_all_night_mover(self):
        h = events.heat(self._fake(), events.Params(level=1))
        self.assertEqual(np.unravel_index(h.argmax(), h.shape)[0] in (2, 3),
                         True)

    def test_night_preset_marks_brief_blobs_faint_not_hidden(self):
        a = self._fake()
        p = zones.preset_params("Night (IR)")
        p.min_dur, p.merge_gap = 0, 0
        evs = events.find(a, p)
        self.assertIn("brief", [e.kind for e in evs])
        self.assertTrue(all("_tip" not in k for k in p.to_json()))


if __name__ == "__main__":
    unittest.main()
