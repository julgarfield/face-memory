"""Unit tests that do not need an installed camera or downloaded models."""

import tempfile
from pathlib import Path
import unittest

import numpy as np

from face_memory import FaceDB, FaceMemory, normalize


class TestFaceMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "people.sqlite3"
        self.db = FaceDB(self.db_path)
        self.photo = np.zeros((110, 100, 3), dtype=np.uint8)
        self.a = np.eye(128, dtype=np.float32)[0]
        self.b = np.eye(128, dtype=np.float32)[1]

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_create_name_persist_and_delete(self):
        pid = self.db.add_unknown([self.a, self.a], self.photo)
        self.assertTrue(self.db.photo_path(pid).exists())
        self.assertEqual(len(self.db.all_embeddings()[pid]), 2)
        self.assertTrue(self.db.set_name(pid, "Dad"))
        self.db.close()
        self.db = FaceDB(self.db_path)
        self.assertEqual(self.db.get_profile(pid)["name"], "Dad")
        self.assertTrue(self.db.delete(pid))
        self.assertIsNone(self.db.get_profile(pid))
        self.assertFalse(self.db.photo_path(pid).exists())

    def test_unknown_is_not_saved_on_first_frame(self):
        model = FaceMemory(self.db, required_sightings=7)
        result = model.observe(self.a, self.photo, 0, set(), set())
        self.assertEqual(result[0].strip(), "Unknown (learning...)")
        self.assertEqual(len(self.db.list_profiles()), 0)

    def test_repeat_face_enrolls_once_then_matches(self):
        model = FaceMemory(self.db, required_sightings=7)
        for i in range(7):
            result = model.observe(self.a, self.photo, i * .15, set(), set())
        self.assertEqual(result, ("Unknown #1", True))
        self.assertEqual(len(self.db.list_profiles()), 1)
        self.assertEqual(model.observe(self.a, self.photo, 1.3, set(), set()),
                         ("Unknown #1", True))
        self.db.set_name(1, "Dad")
        model.reload()
        self.assertEqual(model.observe(self.a, self.photo, 1.5, set(), set()),
                         ("Dad", True))

    def test_different_face_creates_separate_profile(self):
        model = FaceMemory(self.db, required_sightings=7)
        for i in range(7):
            model.observe(self.a, self.photo, i * .15, set(), set())
            model.observe(self.b, self.photo, i * .15, set(), set())
        self.assertEqual(len(self.db.list_profiles()), 2)

    def test_same_profile_not_allocated_twice_in_one_frame(self):
        self.db.add_unknown([self.a], self.photo)
        model = FaceMemory(self.db)
        used = set()
        model.observe(self.a, self.photo, 0, used, set())
        result = model.observe(self.a, self.photo, 0, used, set())
        self.assertEqual(result[0].strip(), "Unknown (learning...)")

    def test_normalization(self):
        self.assertAlmostEqual(float(np.linalg.norm(normalize(self.a * 23))), 1.0)
        with self.assertRaises(ValueError):
            normalize(np.zeros(128, dtype=np.float32))


# The test server is loopback-only, just like the real manager.
class TestDashboard(unittest.TestCase):
    def test_http_manager_lists_names_and_deletes_profiles(self):
        import threading
        from urllib.request import urlopen, Request
        from urllib.parse import urlencode
        from face_memory import DashboardServer

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.sqlite3'
            db = FaceDB(path)
            pid = db.add_unknown([np.eye(128, dtype=np.float32)[0]],
                                 np.zeros((50, 50, 3), dtype=np.uint8))
            db.close()
            server = DashboardServer(('127.0.0.1', 0), path)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                with urlopen(base + '/') as response:
                    self.assertEqual(response.headers['Referrer-Policy'], 'same-origin')
                    content = response.read().decode('utf-8')
                self.assertIn('Unknown #1', content)
                with urlopen(base + f'/photo/{pid}') as response:
                    self.assertEqual(response.headers.get_content_type(), 'image/jpeg')
                payload = urlencode({'id': pid, 'name': 'Dad', 'token': server.token}).encode()
                headers = {'Origin': base}
                request = Request(base + '/name', data=payload, headers=headers, method='POST')
                with urlopen(request) as response:
                    self.assertEqual(response.status, 200)  # 303 redirect followed
                    self.assertIn('Dad', response.read().decode('utf-8'))
                db2 = FaceDB(path)
                try:
                    self.assertEqual(db2.get_profile(pid)['name'], 'Dad')
                finally:
                    db2.close()

                payload = urlencode({'id': pid, 'token': server.token}).encode()
                request = Request(base + '/delete', data=payload, headers=headers, method='POST')
                with urlopen(request) as response:
                    self.assertEqual(response.status, 200)  # 303 redirect followed
                    self.assertNotIn('Dad', response.read().decode('utf-8'))
                with_db = FaceDB(path)
                try:
                    self.assertIsNone(with_db.get_profile(pid))
                    self.assertFalse(with_db.photo_path(pid).exists())
                finally:
                    with_db.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
