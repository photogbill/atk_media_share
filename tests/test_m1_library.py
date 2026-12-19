import json
import os
import stat
import sys
import time
import unittest
from pathlib import Path

from atkmedia import identity, library, paths, sidecar, sources, timefmt
from tests._common import scratch


class PathsTests(unittest.TestCase):
    def test_refuses_c_and_profiles(self):
        for bad in ("C:\\data", "c:/Users/bill/x", "D:\\x\\AppData\\y",
                    "C:\\ProgramData\\atk"):
            with self.assertRaises(ValueError):
                paths.assert_safe_data_root(bad)
        self.assertEqual(str(paths.assert_safe_data_root("D:\\ATK\\data")),
                         "D:\\ATK\\data")
        self.assertFalse(paths.safe_to_write_beside("C:\\Videos"))


class SourcesTests(unittest.TestCase):
    def test_add_remove_never_deletes(self):
        d = scratch("sources")
        dp = paths.DataPaths(d / "data")
        folder = d / "case14"
        folder.mkdir()
        (folder / "a.mkv").write_bytes(b"x")
        book = sources.SourceBook(dp)
        s = book.add_folder(folder)
        self.assertEqual(book.add_folder(folder).id, s.id)   # no duplicate
        book2 = sources.SourceBook(dp)                       # persisted
        self.assertEqual([x.root for x in book2.by_kind("folder")],
                         [str(folder)])
        self.assertTrue(book2.remove(s.id))
        self.assertTrue((folder / "a.mkv").is_file())
        self.assertEqual(sources.SourceBook(dp).by_kind("folder"), [])

    def test_discovered_kinds_stay_apart(self):
        d = scratch("sources2")
        book = sources.SourceBook(paths.DataPaths(d / "data"))
        book.set_discovered(cameras_root=d / "rec", storage_root=d / "ev")
        self.assertEqual([s.kind for s in book.all()], ["cameras", "storage"])
        book.set_analyse_new(book.by_kind("cameras")[0].id, True)
        book2 = sources.SourceBook(paths.DataPaths(d / "data"))
        book2.set_discovered(cameras_root=d / "rec")
        self.assertTrue(book2.by_kind("cameras")[0].analyse_new)


class LibraryTests(unittest.TestCase):
    def test_list_dir_rules(self):
        d = scratch("lib")
        (d / "sub").mkdir()
        (d / "Quarantine").mkdir()
        (d / ".atkmedia").mkdir()
        for n in ("a.mkv", "b.MP4", "c.dav", "d.txt", "e.mkv.atkq",
                  "a.notes.srt", "a.notes.md"):
            (d / n).write_bytes(b"x")
        old = time.time() - 3600
        for n in ("a.mkv", "b.MP4", "c.dav"):
            os.utime(d / n, (old, old))
        (d / "live.mkv").write_bytes(b"x")              # just written
        if hasattr(os, "symlink"):
            try:
                os.symlink(str(d.parent), str(d / "escape"))
            except OSError:
                pass
        dirs, vids = library.list_dir(d, d)
        self.assertEqual([e.name for e in dirs], ["sub"])
        names = [e.name for e in vids]
        self.assertEqual(names, ["a.mkv", "b.MP4", "c.dav", "live.mkv"])
        dav = vids[2]
        self.assertFalse(dav.playable)
        self.assertIn("dav", dav.reason)
        self.assertTrue(vids[3].still_recording)
        self.assertFalse(vids[0].still_recording)


class SidecarTests(unittest.TestCase):
    def test_beside_when_writable(self):
        d = scratch("side")
        v = d / "v.mkv"
        v.write_bytes(b"video")
        sidecar.forget_writable_cache()
        sc = sidecar.SidecarStore(paths.DataPaths(d / "data")).locate(v)
        self.assertTrue(sc.beside)
        self.assertEqual(sc.md, d / "v.notes.md")
        self.assertEqual(sc.journal, d / ".atkmedia" / "v.mkv.notes.jsonl")
        sc.update_meta(analyst="WD")
        self.assertEqual(sc.load_meta()["analyst"], "WD")
        self.assertEqual(v.read_bytes(), b"video")      # untouched

    @unittest.skipIf(sys.platform.startswith("win") or os.geteuid() == 0,
                     "chmod read-only folders: POSIX, non-root")
    def test_data_root_when_read_only(self):
        d = scratch("side_ro")
        ro = d / "ro"
        ro.mkdir()
        v = ro / "v.mkv"
        v.write_bytes(b"video")
        os.chmod(ro, stat.S_IRUSR | stat.S_IXUSR)
        try:
            sidecar.forget_writable_cache()
            store = sidecar.SidecarStore(paths.DataPaths(d / "data"))
            self.assertIsNone(store.locate(v))          # needs the hash
            sha = identity.sha256_of(v)
            sc = store.locate(v, sha)
            self.assertFalse(sc.beside)
            self.assertIn(sha, str(sc.md))
            sc.update_meta(x=1)
        finally:
            os.chmod(ro, stat.S_IRWXU)


class IdentityTests(unittest.TestCase):
    def test_compare(self):
        d = scratch("ident")
        v = d / "v.mkv"
        v.write_bytes(b"one")
        q = identity.Quick.of(v)
        sha = identity.sha256_of(v)
        stored = {"quick": q.to_json(), "sha256": sha}
        self.assertEqual(identity.compare(None, q), "new")
        self.assertEqual(identity.compare(stored, q), "same")
        v.write_bytes(b"two!")
        q2 = identity.Quick.of(v)
        self.assertEqual(identity.compare(stored, q2), "touched")
        self.assertEqual(identity.compare(stored, q2,
                                          identity.sha256_of(v)), "changed")


class TimeTests(unittest.TestCase):
    def test_names(self):
        cam, ep, tag = timefmt.atkwatch_name("cam01__20261217_230000.mkv")
        self.assertEqual((cam, tag), ("cam01", ""))
        self.assertEqual(timefmt.wall(ep), "2026-12-17 23:00:00")
        self.assertEqual(timefmt.atkwatch_name(
            "cam01__20261217_230000__live.mkv")[2], "live")
        self.assertIsNone(timefmt.atkwatch_name("holiday.mp4"))
        self.assertEqual(timefmt.wall(timefmt.name_start_epoch(
            "VID_20261201_101112.mp4")), "2026-12-01 10:11:12")
        self.assertEqual(timefmt.srt_time(3725.5), "01:02:05,500")
        self.assertAlmostEqual(timefmt.parse_srt_time("01:02:05,500"), 3725.5)


if __name__ == "__main__":
    unittest.main()
