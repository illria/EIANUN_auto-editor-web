"""FCP7 XML 生成 / 解析 的单元测试。"""
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from tests import _envsetup  # noqa: F401  (必须先设置环境变量)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from autoeditor.config import NAS_ROOT, MAC_NAS_ROOT
from autoeditor.timeline import resolve_xml_rate, frame_align_and_merge_segments
from autoeditor.xml_export import build_ai_export_xml, parse_keep_segments_from_premiere_xml


class TestBuildAiExportXml(unittest.TestCase):
    def _build(self, filename="录屏 测试.mp4", fps_val=29.97, segments=((0.0, 1.0), (3.0, 4.0))):
        xml_timebase, xml_ntsc, fps = resolve_xml_rate(fps_val)
        total_frames = round(10.0 * fps)
        export_segments = frame_align_and_merge_segments(list(segments), fps)
        xml = build_ai_export_xml(
            filename, os.path.join(NAS_ROOT, "input", filename), 1920, 1080,
            fps, xml_timebase, xml_ntsc, total_frames, export_segments,
        )
        return xml, fps, total_frames, export_segments

    def test_ntsc_rate_29_97(self):
        xml, fps, total_frames, _ = self._build(fps_val=29.97)
        root = ET.fromstring(xml)  # 必须能解析
        self.assertEqual(root.tag, "xmeml")
        seq = root.find("sequence")
        self.assertEqual(seq.find("rate/timebase").text, "30")
        self.assertEqual(seq.find("rate/ntsc").text, "TRUE")
        self.assertEqual(seq.find("duration").text, str(total_frames))

    def test_rate_25_and_24(self):
        for fps_val, tb in [(25, "25"), (24, "24"), (50, "50"), (60, "60")]:
            xml, *_ = self._build(fps_val=fps_val)
            root = ET.fromstring(xml)
            self.assertEqual(root.find("sequence/rate/timebase").text, tb)
            self.assertEqual(root.find("sequence/rate/ntsc").text, "FALSE")

    def test_filename_escaping(self):
        # 带 & < > 的文件名必须生成合法 XML，且解析后内容还原
        xml, *_ = self._build(filename="a&b<c>测试.mp4")
        root = ET.fromstring(xml)
        seq = root.find("sequence")
        self.assertIn("a&b<c>测试.mp4", seq.find("name").text)
        clips = seq.findall("./media/video/track/clipitem")
        self.assertEqual(len(clips), 2)
        self.assertIn("a&b<c>测试.mp4", clips[0].find("name").text)
        # pathurl 走 Mac 映射，同样被转义
        purl = clips[0].find("./file/pathurl").text
        self.assertEqual(purl, f"file://localhost{MAC_NAS_ROOT}/input/a&b<c>测试.mp4")

    def test_clip_frames_and_timebase(self):
        xml, fps, total_frames, export_segments = self._build(fps_val=30.0)
        root = ET.fromstring(xml)
        clips = root.findall("./sequence/media/video/track/clipitem")
        self.assertEqual(len(clips), 2)
        c0 = clips[0]
        # 30fps：0~1.0s → in 0 / out 30
        self.assertEqual((c0.find("in").text, c0.find("out").text), ("0", "30"))
        # 第二条从第一条的输出时长接着排：start=30
        self.assertEqual(c0.find("start").text, "0")
        self.assertEqual(clips[1].find("start").text, "30")
        # 同样的切点应出现在 audio 轨
        aclips = root.findall("./sequence/media/audio/track/clipitem")
        self.assertEqual(len(aclips), 2)

    def test_segments_merged_consistently(self):
        # 0~1.0 与 1.1~2.0 的间隔 0.1s <= 0.18s，应被合并为一个 clip
        xml, *_ = self._build(fps_val=30.0, segments=((0.0, 1.0), (1.1, 2.0)))
        root = ET.fromstring(xml)
        clips = root.findall("./sequence/media/video/track/clipitem")
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].find("out").text, "60")


class TestParseKeepSegments(unittest.TestCase):
    def test_roundtrip(self):
        _, fps, _, export_segments = TestBuildAiExportXml()._build(fps_val=30.0)
        xml_timebase, xml_ntsc, fps2 = resolve_xml_rate(30.0)
        xml = build_ai_export_xml(
            "x.mp4", os.path.join(NAS_ROOT, "input", "x.mp4"), 1920, 1080,
            fps2, xml_timebase, xml_ntsc, 300, export_segments,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as f:
            f.write(xml)
            path = f.name
        try:
            segs = parse_keep_segments_from_premiere_xml(path)
        finally:
            os.remove(path)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0][0], 0.0, places=3)
        self.assertAlmostEqual(segs[0][1], 1.0, places=3)
        self.assertAlmostEqual(segs[1][0], 3.0, places=3)
        self.assertAlmostEqual(segs[1][1], 4.0, places=3)


if __name__ == "__main__":
    unittest.main()
