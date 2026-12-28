"""时间轴换算 / XML 帧率 / 片段合并 —— 纯函数，无外部依赖，方便单元测试。"""


MERGE_GAP_SEC = 0.18
_XML_RATE_TABLE = [
    (23.976, 24, True),
    (24.0, 24, False),
    (25.0, 25, False),
    (29.97, 30, True),
    (30.0, 30, False),
    (47.952, 48, True),
    (48.0, 48, False),
    (50.0, 50, False),
    (59.94, 60, True),
    (60.0, 60, False),
]


def format_srt_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def map_time_to_cut(t, segments):
    new_t = 0.0
    for s, e in segments:
        if t <= s:
            return new_t
        elif t <= e:
            return new_t + (t - s)
        else:
            new_t += (e - s)
    return new_t


def map_asr_segment_to_cut_ranges(orig_start, orig_end, keep_segments):
    """
    把 ASR 原始时间轴片段映射到剪辑后的时间轴。

    之前直接 map_time_to_cut(orig_start/orig_end) 会把处于删除区、静音 margin 区的字幕
    提前映射到输出时间线，表现为“没声音的地方先出现字幕”。
    这里先求 ASR 片段和保留片段的交集，再映射交集，保证字幕只落在真正保留的视频/音频范围内。
    """
    try:
        orig_start = float(orig_start)
        orig_end = float(orig_end)
    except Exception:
        return []

    ranges = []
    cut_cursor = 0.0
    for s, e in keep_segments:
        s = float(s)
        e = float(e)
        if e <= s:
            continue

        ov_s = max(orig_start, s)
        ov_e = min(orig_end, e)
        if ov_e - ov_s > 0.05:
            ranges.append((cut_cursor + (ov_s - s), cut_cursor + (ov_e - s)))

        cut_cursor += (e - s)

    return ranges


def resolve_xml_rate(fps_val):
    """把 ffprobe 帧率换算成 FCP7 XML 的 (timebase, ntsc, 实际帧率)。

    以前 XML 只写 30 / 60 两档（fps_val > 45 → 60，否则 30），
    24、25、29.97fps 素材的切点在剪辑软件里会错位。
    FCP7 XML 用「整数 timebase + ntsc」表示分数帧率：
    29.97 = timebase 30 + ntsc TRUE，23.976 = 24 + TRUE，59.94 = 60 + TRUE。
    """
    try:
        f = float(fps_val)
    except Exception:
        f = 30.0
    if f <= 0:
        f = 30.0
    best = min(_XML_RATE_TABLE, key=lambda x: abs(x[0] - f))
    if abs(best[0] - f) <= max(0.02, best[0] * 0.002):
        _nominal, tb, ntsc = best
        real = tb / 1.001 if ntsc else float(tb)
        return tb, ntsc, real
    tb = max(1, min(120, int(round(f))))
    return tb, False, float(tb)


def xml_rate_tag(timebase, ntsc):
    """FCP7 XML 的 <rate> 元素文本。"""
    return "<rate><timebase>{}</timebase><ntsc>{}</ntsc></rate>".format(
        int(timebase), "TRUE" if ntsc else "FALSE"
    )


def xml_escape(text):
    """XML 文本转义：文件名/路径带 & < > " ' 时不再生成坏 XML。"""
    from xml.sax.saxutils import escape
    return escape(str(text), {'"': "&quot;", "'": "&apos;"})


def merge_close_segments(segments, gap=MERGE_GAP_SEC):
    """把间隔 <= gap 秒的相邻片段合并（输入需已按时间排序）。

    以前只有 MP4 渲染（ffmpeg_render_once）会合并 0.18s 的片段，XML 不合并，
    两条时间线会对不齐。现在统一在生成 XML 前合并一次，XML / SRT 映射 / MP4 共用。
    """
    merged = []
    for s, e in segments:
        s = float(s)
        e = float(e)
        if e <= s:
            continue
        if merged and s <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(float(s), float(e)) for s, e in merged]


def frame_align_and_merge_segments(segments, fps, gap=MERGE_GAP_SEC):
    """把秒级片段按帧边界取整（round(s*fps)），再合并间隔 <= gap 的相邻片段。

    XML / SRT 时间映射 / MP4 渲染共用同一份结果，保证三条时间线一致。
    """
    aligned = []
    for s, e in segments:
        s_f = int(round(float(s) * fps))
        e_f = int(round(float(e) * fps))
        if e_f > s_f:
            aligned.append((s_f / fps, e_f / fps))
    return merge_close_segments(aligned, gap)
