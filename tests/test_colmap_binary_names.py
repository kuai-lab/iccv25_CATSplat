"""CPU-only regressions for benign UTF-8 image names in COLMAP binary models.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_colmap_binary_names.py' -v
"""
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

# Import the actual standalone utility without requiring the GPU training stack.
spec = importlib.util.spec_from_file_location(
    "colmap_utils", Path(__file__).resolve().parents[1] / "datasets" / "colmap_utils.py"
)
colmap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colmap)


def fixture(image_id, name, points):
    return colmap.Image(
        image_id,
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.25, -2.0, 3.0]),
        7,
        name,
        np.array([(x, y) for x, y, _ in points], dtype=float).reshape(-1, 2),
        np.array([point_id for _, _, point_id in points], dtype=np.int64),
    )


def expected_file(records):
    """Independent format oracle: count, fixed image metadata, NUL-terminated
    name bytes, observation count, and (x, y, point3D ID) triples."""
    data = struct.pack("<Q", len(records))
    for image_id, name_bytes, points in records:
        data += struct.pack("<i7di", image_id, 1.0, 0.0, 0.0, 0.0, 0.25, -2.0, 3.0, 7)
        data += name_bytes + b"\x00"
        data += struct.pack("<Q", len(points))
        data += b"".join(struct.pack("<ddq", *point) for point in points)
    return data


POINTS = [(1.25, 2.5, 101), (5.0, 6.0, -1)]
# Literal UTF-8 byte sequences, not computed by the code under test.
NAMES = [
    ("photo.png", b"photo.png"),
    ("서울.png", b"\xec\x84\x9c\xec\x9a\xb8.png"),
    ("café.jpg", b"caf\xc3\xa9.jpg"),
    ("folder/🌸.png", b"folder/\xf0\x9f\x8c\xb8.png"),
]


class BinaryImageNameTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "images.bin"

    def assert_record(self, actual, expected):
        self.assertEqual((actual.id, actual.camera_id, actual.name),
                         (expected.id, expected.camera_id, expected.name))
        for attr in ("qvec", "tvec", "xys", "point3D_ids"):
            np.testing.assert_array_equal(getattr(actual, attr), getattr(expected, attr))

    def check_read(self, name, name_bytes):
        self.path.write_bytes(expected_file([(13, name_bytes, POINTS)]))
        images = colmap.read_images_binary(self.path)
        self.assertEqual(list(images), [13])
        self.assert_record(images[13], fixture(13, name, POINTS))

    def check_write(self, name, name_bytes):
        colmap.write_images_binary({13: fixture(13, name, POINTS)}, self.path)
        self.assertEqual(self.path.read_bytes(), expected_file([(13, name_bytes, POINTS)]))

    def test_read_ascii(self):
        self.check_read(*NAMES[0])

    def test_write_ascii(self):
        self.check_write(*NAMES[0])

    def test_read_korean(self):
        self.check_read(*NAMES[1])

    def test_write_korean(self):
        self.check_write(*NAMES[1])

    def test_read_accented_latin(self):
        self.check_read(*NAMES[2])

    def test_write_accented_latin(self):
        self.check_write(*NAMES[2])

    def test_read_four_byte_utf8(self):
        self.check_read(*NAMES[3])

    def test_write_four_byte_utf8(self):
        self.check_write(*NAMES[3])

    def test_multiple_records_and_empty_observations(self):
        images = {
            i: fixture(i, name, POINTS if i % 2 else [])
            for i, (name, _) in enumerate(NAMES, 11)
        }
        records = [(i, name_bytes, POINTS if i % 2 else [])
                   for i, (_, name_bytes) in enumerate(NAMES, 11)]
        colmap.write_images_binary(images, self.path)
        self.assertEqual(self.path.read_bytes(), expected_file(records))
        result = colmap.read_images_binary(self.path)
        self.assertEqual(list(result), list(images))
        for i in images:
            self.assert_record(result[i], images[i])

    def test_binary_model_integration(self):
        camera = colmap.Camera(7, "PINHOLE", 640, 480, np.array([500., 500., 320., 240.]))
        image = fixture(13, NAMES[1][0], POINTS)
        point = colmap.Point3D(101, np.array([1., 2., 3.]), np.array([1, 2, 3]),
                               0.1, np.array([13]), np.array([0]))
        colmap.write_model({7: camera}, {13: image}, {101: point}, self.tmp.name, ".bin")
        cams, imgs, pts = colmap.read_model(self.tmp.name)
        self.assert_record(imgs[13], image)
        np.testing.assert_array_equal(cams[7].params, camera.params)
        np.testing.assert_array_equal(pts[101].xyz, point.xyz)
        np.testing.assert_array_equal(pts[101].image_ids, point.image_ids)
        np.testing.assert_array_equal(pts[101].point2D_idxs, point.point2D_idxs)


if __name__ == "__main__":
    unittest.main()
