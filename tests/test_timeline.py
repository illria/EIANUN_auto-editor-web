"""时间轴换算 / XML 帧率 / 片段合并 的单元测试（纯函数，无外部依赖）。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from autoeditor.timeline import (
    format_srt_time,
    map_time_to_cut,
    map_asr_segment_to_cut_ranges,
    resolve_xml_rate,
    xml_rate_tag,
    xml_escape,
    merge_close_segments,
    frame_align_and_merge_segments,
    MERGE_GAP_SEC,
)


class TestSrtTime(unittest.TestCase):
    def test_format_srt_time(self):
        self.assertEqual(format_srt_time(0), "00:00:00,000")
        self.assertEqual(format_srt_time(3661.5), "01:01:01,500")
        self.assertEqual(format_srt_time(59.999), "00:00:59,999")

    def test_map_time_to_cut(self):
        keep = [(10.0, 20.0), (30.0, 40.0)]
        self.assertEqual(map_time_to_cut(5.0, keep), 0.0)      # 删除区前面
        self.assertEqual(map_time_to_cut(15.0, keep), 5.0)     # 第一段中间
        self.assertEqual(map_time_to_cut(25.0, keep), 10.0)    # 两段之间
        self.assertEqual(map_time_to_cut(35.0, keep), 15.0)    # 第二段中间

    def test_map_asr_segment_to_cut_ranges(self):
        keep = [(10.0, 20.0), (30.0, 40.0)]
        self.assertEqual(map_asr_segment_to_cut_ranges(12.0, 18.0, keep), [(2.0, 8.0)])
        self.assertEqual(
            map_asr_segment_to_cut_ranges(15.0, 35.0, keep),
            [(5.0, 10.0), (10.0, 15.0)],
        )
        self.assertEqual(map_asr_segment_to_cut_ranges(0.0, 5.0, keep), [])
        self.assertEqual(map_asr_segment_to_cut_ranges("bad", 5.0, keep), [])


class TestXmlRate(unittest.TestCase):
    def test_common_rates(self):
        cases = {
            23.976: (24, True),
            24: (24, False),
            25: (25, False),
            29.97: (30, True),
            30: (30, False),
            50: (50, False),
            59.94: (60, True),
            60: (60, False),
        }
        for fps_val, (tb, ntsc) in cases.items():
            got_tb, got_ntsc, real = resolve_xml_rate(fps_val)
            self.assertEqual((got_tb, got_ntsc), (tb, ntsc), fps_val)
            # 实际帧率要接近输入（29.97 → 30/1.001）
            self.assertAlmostEqual(real, fps_val if not ntsc else tb / 1.001, places=2)

    def test_fallback_and_invalid(self):
        tb, ntsc, real = resolve_xml_rate(44.3)
        self.assertEqual((tb, ntsc), (44, False))
        tb, ntsc, real = resolve_xml_rate(0)
        self.assertEqual((tb, ntsc), (30, False))
        tb, ntsc, real = resolve_xml_rate("oops")
        self.assertEqual((tb, ntsc), (30, False))

    def test_xml_rate_tag(self):
        self.assertEqual(
            xml_rate_tag(30, True),
            "<rate><timebase>30</timebase><ntsc>TRUE</ntsc></rate>",
        )
        self.assertEqual(
            xml_rate_tag(25, False),
            "<rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>",
        )


class TestMergeAndEscape(unittest.TestCase):
    def test_merge_close_segments(self):
        self.assertEqual(MERGE_GAP_SEC, 0.18)
        merged = merge_close_segments([(0.0, 1.0), (1.1, 2.0), (2.3, 3.0), (5.0, 6.0)])
        self.assertEqual(merged, [(0.0, 2.0), (2.3, 3.0), (5.0, 6.0)])

    def test_merge_ignores_empty(self):
        self.assertEqual(merge_close_segments([(1.0, 1.0), (2.0, 1.5)]), [])

    def test_frame_align(self):
        # 30fps：0~1.0s 是 0~30 帧，1.1~2.0s 是 33~60 帧；间隔 0.1s 会被合并
        out = frame_align_and_merge_segments([(0.0, 1.0), (1.1, 2.0)], 30.0)
        self.assertEqual(out, [(0.0, 2.0)])
        # 50fps：0.01s 小于一帧（0.02s）会被丢掉
        out = frame_align_and_merge_segments([(0.0, 0.01), (0.0, 1.0)], 50.0)
        self.assertEqual(out, [(0.0, 1.0)])

    def test_xml_escape(self):
        self.assertEqual(xml_escape('a&b<c>"d"'), "a&amp;b&lt;c&gt;&quot;d&quot;")


if __name__ == "__main__":
    unittest.main()
