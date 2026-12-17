"""Kiểm tra VideoSR bằng hai video tự sinh trong thư mục tạm."""

from collections import Counter
import csv
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np
from PIL import Image

from ai.scripts.build_video_dataset import build, next_split, synchronized


def video(path, scale, values, fps=4):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=fps)
        stream.codec_context.width, stream.codec_context.height = 96 * scale, 54 * scale
        stream.codec_context.pix_fmt = "yuv420p"
        for value in values:
            pixels = np.full((stream.codec_context.height, stream.codec_context.width, 3), value, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class VideoDatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "raw" / "001"
        self.raw.mkdir(parents=True)
        self.csv = self.root / "metadata.csv"

    def test_extract_filter_skip_and_extend(self):
        video(self.raw / "LR.mkv", 1, [20, 20, 90, 150])
        video(self.raw / "HR.mkv", 2, [24, 24, 220, 154])
        self.assertEqual(build(self.root, 0.25), 0)
        with self.csv.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([float(r["lr_pts_s"]) for r in rows], [0, 0.75])
        for side in ("LR", "HR"):
            path = self.root / "train" / side / "001_000001.png"
            with av.open(str(self.raw / f"{side}.mkv")) as container, Image.open(path) as image:
                np.testing.assert_array_equal(image, next(container.decode(video=0)).to_image())
        stamp = self.csv.stat().st_mtime_ns
        self.assertEqual(build(self.root, 0.25), 0)
        self.assertEqual(build(self.root, 1), 1)
        self.assertEqual(self.csv.stat().st_mtime_ns, stamp)
        other = self.raw.parent / "002"
        other.mkdir()
        video(other / "LR.mkv", 1, [10, 50])
        video(other / "HR.mkv", 2, [10, 30, 50, 70], fps=8)
        self.assertEqual(build(self.root, 0.25), 0)
        with self.csv.open() as handle:
            extended = list(csv.DictReader(handle))
        self.assertEqual(extended[:2], rows)
        self.assertEqual([row["split"] for row in extended], ["train", "train", "val", "val"])
        self.assertTrue(all(row["lr_pts_s"] == row["hr_pts_s"] for row in extended))

    def test_invalid_sources(self):
        video(self.raw / "LR.mkv", 1, [20, 40])
        self.assertEqual(build(self.root, 3), 1)
        video(self.raw / "HR.mkv", 1, [20, 40])
        self.assertEqual(build(self.root, 3), 1)
        self.assertFalse(self.csv.exists())

    def test_existing_png_is_preserved(self):
        video(self.raw / "LR.mkv", 1, [20, 40])
        video(self.raw / "HR.mkv", 2, [20, 40])
        original = self.root / "train" / "HR" / "001_000001.png"
        original.parent.mkdir(parents=True)
        original.write_bytes(b"existing")
        self.assertEqual(build(self.root, 3), 1)
        self.assertEqual(original.read_bytes(), b"existing")
        self.assertFalse((self.root / "train" / "LR" / original.name).exists())
        self.assertFalse(self.csv.exists())

    def test_timestamp_gap(self):
        left = iter((t, None) for t in (0, 0.1, 0.2, 0.3, 0.4))
        right = iter((t, None) for t in (0.001, 0.1, 0.22, 0.3, 0.4))
        pairs = synchronized(left, right, 0.2, 0.01)
        self.assertEqual([l[0] for l, _ in pairs], [0, 0.3, 0.4])

    def test_video_split(self):
        assigned = {}
        for i in range(10):
            assigned[i] = next_split(assigned)
        self.assertEqual(Counter(assigned.values()), {"train": 8, "val": 1, "test": 1})
