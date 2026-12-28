"""FCP7 XML 导出 / 解析。

- build_ai_export_xml(): 把已按帧边界对齐并合并过的片段写成剪映 / Final Cut 可导入的 xmeml。
  片段来自 timeline.frame_align_and_merge_segments()，与 MP4 渲染、SRT 时间映射共用同一份。
- parse_keep_segments_from_premiere_xml(): 读取 auto-editor 导出的 Premiere XML。
"""
import xml.etree.ElementTree as ET

from .config import to_mac_path
from .timeline import xml_escape, xml_rate_tag


def build_ai_export_xml(selected_file, input_path, export_width, export_height,
                        fps, xml_timebase, xml_ntsc, total_frames, export_segments):
    """生成 xmeml，返回 XML 字符串。"""
    xml_rate = xml_rate_tag(xml_timebase, xml_ntsc)
    mac_path = to_mac_path(input_path)
    mac_path = f"file://localhost{mac_path}"
    xml_file = xml_escape(selected_file)
    xml_mac_path = xml_escape(mac_path)

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <xmeml version="4">
      <sequence>
        <name>🎬[AI已粗剪]_{xml_file}</name>
        <duration>{total_frames}</duration>
        {xml_rate}
        <media>
          <video>
    <format>
      <samplecharacteristics>
        {xml_rate}
        <width>{int(export_width)}</width><height>{int(export_height)}</height>
        <pixelaspectratio>square</pixelaspectratio>
      </samplecharacteristics>
    </format>
    <track>"""

    c_out = 0
    v_clips = ""
    a_clips = ""

    for i, (s, e) in enumerate(export_segments):
        s_f = int(round(s * fps))
        e_f = int(round(e * fps))
        dur_f = e_f - s_f
        if dur_f <= 0:
            continue

        if i == 0:
            file_tag = f"""
            <file id="file-1">
              <name>{xml_file}</name>
              <pathurl>{xml_mac_path}</pathurl>
              {xml_rate}
              <duration>{total_frames}</duration>
              <media>
                <video>
                  <samplecharacteristics>
                    {xml_rate}
                    <width>{int(export_width)}</width><height>{int(export_height)}</height>
                    <pixelaspectratio>square</pixelaspectratio>
                  </samplecharacteristics>
                </video>
                <audio>
                  <samplecharacteristics>
                    <depth>16</depth>
                    <samplerate>48000</samplerate>
                  </samplecharacteristics>
                  <channelcount>2</channelcount>
                </audio>
              </media>
            </file>"""
        else:
            file_tag = """<file id="file-1"/>"""

        v_clips += f"""
          <clipitem id="vclip-{i}">
            <name>{xml_file}</name>
            <enabled>TRUE</enabled><duration>{total_frames}</duration>
            {xml_rate}
            <start>{c_out}</start><end>{c_out + dur_f}</end><in>{s_f}</in><out>{e_f}</out>
            {file_tag}
          </clipitem>"""

        a_clips += f"""
          <clipitem id="aclip-{i}">
            <name>{xml_file}</name>
            <enabled>TRUE</enabled><duration>{total_frames}</duration>
            {xml_rate}
            <start>{c_out}</start><end>{c_out + dur_f}</end><in>{s_f}</in><out>{e_f}</out>
            <file id="file-1"/>
            <sourcetrack><mediatype>audio</mediatype><trackindex>1</trackindex></sourcetrack>
          </clipitem>"""

        c_out += dur_f

    xml += v_clips + f"""
    </track>
          </video>
          <audio>
    <format>
      <samplecharacteristics>
        <depth>16</depth><samplerate>48000</samplerate>
      </samplecharacteristics>
    </format>
    <track>
    {a_clips}
    </track>
          </audio>
        </media>
      </sequence>
    </xmeml>"""

    return xml


def parse_keep_segments_from_premiere_xml(xml_path):
    """
    从 auto-editor 导出的 Premiere XML 里读取保留片段，返回 [(start_sec, end_sec), ...]。
    只读 video track，避免 audio clipitem 重复。
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    clipitems = root.findall(".//video//track//clipitem")
    if not clipitems:
        clipitems = list(root.iter("clipitem"))

    segments = []
    fps = 30.0

    for clipitem in clipitems:
        try:
            in_elem = clipitem.find("in")
            out_elem = clipitem.find("out")
            if in_elem is None or out_elem is None:
                continue
            if in_elem.text is None or out_elem.text is None:
                continue
            if in_elem.text.strip() == "-1":
                continue

            in_frame = float(in_elem.text)
            out_frame = float(out_elem.text)
            if out_frame <= in_frame:
                continue

            rate_elem = clipitem.find(".//timebase")
            if rate_elem is not None and rate_elem.text:
                fps = float(rate_elem.text)

            segments.append((round(in_frame / fps, 4), round(out_frame / fps, 4)))
        except Exception:
            continue

    # 去重并合并极近的片段
    segments = sorted(list(set(segments)))
    merged = []
    for s, e in segments:
        if not merged or s > merged[-1][1] + 0.02:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)

    return [(float(s), float(e)) for s, e in merged]
