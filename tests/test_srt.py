"""SRT 生成 / 读取 的单元测试。"""
import os
import sys
import tempfile
import unittest

from tests import _envsetup  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from autoeditor.srt import (
    write_srt_segments_raw,
    write_srt_from_segments,
    read_srt_to_segments,
    parse_srt_timecode,
    normalize_srt_segments_for_display,
)


class TestSrt(unittest.TestCase):
    def test_parse_srt_timecode(self):
        self.assertAlmostEqual(parse_srt_timecode("00:00:01,234"), 1.234, places=3)
        self.assertAlmostEqual(parse_srt_timecode("01:02:03,500"), 3723.5, places=3)

    def test_write_raw_and_read_roundtrip(self):
        segs = [
            {"start": 0.0, "end": 1.5, "text": "第一句"},
            {"start": 2.0, "end": 3.25, "text": "第二句英文 mixed"},
        ]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.srt")
            write_srt_segments_raw(segs, p)
            raw = open(p, encoding="utf-8").read()
            self.assertIn("1\n00:00:00,000 --> 00:00:01,500\n第一句", raw)
            self.assertIn("2\n00:00:02,000 --> 00:00:03,250\n第二句英文 mixed", raw)
            back = read_srt_to_segments(p)
            self.assertEqual(len(back), 2)
            self.assertAlmostEqual(back[1]["start"], 2.0, places=3)
            self.assertAlmostEqual(back[1]["end"], 3.25, places=3)
            self.assertEqual(back[1]["text"], "第二句英文 mixed")

    def test_write_from_segments_splits_long_text(self):
        segs = [{"start": 0.0, "end": 6.0, "text": "这是一句很长很长的话" * 4}]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.srt")
            write_srt_from_segments(segs, p)
            back = read_srt_to_segments(p)
            self.assertGreater(len(back), 1)  # 被拆成多条短字幕
            self.assertTrue(all(b["end"] > b["start"] for b in back))

    def test_write_raw_skips_invalid(self):
        segs = [
            {"start": 1.0, "end": 1.0, "text": "零时长"},
            {"start": 2.0, "end": 3.0, "text": ""},
            {"start": 4.0, "end": 5.0, "text": "保留"},
        ]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.srt")
            write_srt_segments_raw(segs, p)
            back = read_srt_to_segments(p)
            self.assertEqual(len(back), 1)
            self.assertEqual(back[0]["text"], "保留")

    def test_normalize_returns_segments(self):
        out = normalize_srt_segments_for_display([{"start": 0.0, "end": 2.0, "text": "你好 世界"}])
        self.assertIsInstance(out, list)
        self.assertTrue(out and "start" in out[0] and "end" in out[0] and "text" in out[0])


if __name__ == "__main__":
    unittest.main()
