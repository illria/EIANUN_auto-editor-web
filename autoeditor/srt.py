"""字幕文本清洗与 SRT 读写。"""
from __future__ import annotations

import os
import re

from .timeline import (
    format_srt_time,
)


from .config import (
    SRT_DIR,
)
from .util import (
    _clean_subtitle_text,
    _join_caption_text,
    _strip_for_subtitle_compare,
)


def get_srt_video_list():
    if not os.path.exists(SRT_DIR):
        return ["❌ SRT 目录不存在"]

    files = [
        f for f in os.listdir(SRT_DIR)
        if f.lower().endswith((".mp4", ".mov", ".mkv", ".wav", ".mp3", ".m4a"))
    ]
    files.sort(key=lambda x: os.path.getmtime(os.path.join(SRT_DIR, x)), reverse=True)
    return files if files else ["📂 srt 目录为空"]


def _subtitle_core_len(text):
    return len(_strip_for_subtitle_compare(text))


def _finalize_subtitle_text(text, punctuation_style="少标点"):
    """
    写入 SRT 前的最终字幕文本清理。

    目标：
    - 口播字幕少标点，避免 LLM 把每条字幕都加满逗号/句号；
    - 不改时间轴，不改词序，只做符号层面的清理；
    - 保持单行。
    """
    text = _clean_subtitle_text(text)
    if not text:
        return ""

    # 统一常见中文/英文符号。
    repl = {
        "，": "", ",": "", "、": "", "；": "", ";": "",
        "：": "", ":": "", "“": "", "”": "", "‘": "", "’": "",
        "《": "", "》": "", "【": "", "】": "", "（": "", "）": "",
        "(": "", ")": "", "[": "", "]": "", "…": "",
    }
    for a, b in repl.items():
        text = text.replace(a, b)

    # 多个句末标点合并；默认也去掉句号，让字幕更像剪映口播字幕。
    text = re.sub(r"[。]{1,}$", "", text)
    text = re.sub(r"[!！]{2,}", "！", text)
    text = re.sub(r"[?？]{2,}", "？", text)

    # 去掉行首行尾残留标点。
    text = re.sub(r"^[。.!！?？\-—_\s]+", "", text)
    text = re.sub(r"[，,、；;：:。.!！?？\-—_\s]+$", "", text)
    return _clean_subtitle_text(text)


def _can_merge_subtitle_text(a, b, max_chars=22):
    a = _finalize_subtitle_text(a)
    b = _finalize_subtitle_text(b)
    if not a or not b:
        return False
    return len(_join_caption_text(a, b)) <= max_chars


def repair_short_subtitle_fragments(segments, max_chars=22, max_gap=0.28):
    """
    修复“填进 / 去”这种单字碎片字幕。

    只合并很短的字幕片段，不重新识别、不重算全局时间轴。
    单字/极短字幕优先并入上一条；上一条太长或有明显间隔时并入下一条。
    """
    items = []
    for s in segments or []:
        try:
            start = float(s.get("start", 0))
            end = float(s.get("end", 0))
            text = _finalize_subtitle_text(s.get("text", ""))
        except Exception:
            continue
        if text and end > start:
            ns = dict(s)
            ns["start"] = start
            ns["end"] = end
            ns["text"] = text
            items.append(ns)

    if not items:
        return []

    # 第一遍：单字/极短片段并到上一条，解决“填进 / 去”。
    out = []
    for item in items:
        txt = item["text"]
        core_len = _subtitle_core_len(txt)
        dur = item["end"] - item["start"]
        is_tiny = core_len <= 1 or (core_len <= 2 and dur <= 0.75)
        if is_tiny and out:
            prev = out[-1]
            gap = item["start"] - prev["end"]
            prev_text = prev.get("text", "")
            # 上一条不是完整句，且距离很近，就合并。
            if gap <= max_gap and not str(prev_text).endswith(("。", "！", "？", "!", "?")) and _can_merge_subtitle_text(prev_text, txt, max_chars=max_chars):
                prev["text"] = _finalize_subtitle_text(_join_caption_text(prev_text, txt))
                prev["end"] = max(prev["end"], item["end"])
                continue
        out.append(item)

    # 第二遍：如果开头或某些位置仍有单字，尝试并入下一条。
    repaired = []
    i = 0
    while i < len(out):
        item = out[i]
        txt = item["text"]
        core_len = _subtitle_core_len(txt)
        dur = item["end"] - item["start"]
        is_tiny = core_len <= 1 or (core_len <= 2 and dur <= 0.75)
        if is_tiny and i + 1 < len(out):
            nxt = out[i + 1]
            gap = nxt["start"] - item["end"]
            if gap <= max_gap and _can_merge_subtitle_text(txt, nxt.get("text", ""), max_chars=max_chars):
                nn = dict(nxt)
                nn["start"] = min(item["start"], nxt["start"])
                nn["text"] = _finalize_subtitle_text(_join_caption_text(txt, nxt.get("text", "")))
                repaired.append(nn)
                i += 2
                continue
        repaired.append(item)
        i += 1

    # 防止合并后时间重叠。
    cleaned = []
    last_end = 0.0
    for item in repaired:
        s0 = max(float(item["start"]), last_end)
        e0 = max(float(item["end"]), s0 + 0.20)
        txt = _finalize_subtitle_text(item.get("text", ""))
        if txt:
            nn = dict(item)
            nn["start"] = s0
            nn["end"] = e0
            nn["text"] = txt
            cleaned.append(nn)
            last_end = e0
    return cleaned


def _split_text_for_subtitle(text, max_chars=18):
    """
    把过长字幕拆成单行字幕。
    中文按标点优先拆；没有标点时按长度兜底拆。
    注意：这里不再生成两行字幕，每条 SRT 文本都保持一行。
    """
    text = _clean_subtitle_text(text)
    if not text:
        return []

    # 先按常见中英文标点拆，保留标点。
    units = []
    buf = ""
    stops = set("，。！？；,.!?;、")
    for ch in text:
        buf += ch
        if ch in stops:
            if buf.strip():
                units.append(buf.strip())
            buf = ""
    if buf.strip():
        units.append(buf.strip())

    # 按单行最大字符数拆分，避免剪映里自动换成两行。
    chunks = []
    for unit in units:
        if len(unit) <= max_chars:
            chunks.append(unit)
            continue
        start = 0
        while start < len(unit):
            chunks.append(unit[start:start + max_chars].strip())
            start += max_chars

    # 合并过短碎片，但合并后仍不能超过单行最大字符数。
    merged = []
    for c in chunks:
        if not c:
            continue
        if merged and len(merged[-1]) + len(c) <= max_chars and len(c) <= 6:
            merged[-1] += c
        else:
            merged.append(c)

    return merged or [text]


def _wrap_subtitle_lines(text, line_chars=18):
    """保持字幕单行；不插入换行符。"""
    return _clean_subtitle_text(text)


def normalize_srt_segments_for_display(segments, max_caption_chars=16, max_caption_duration=2.8):
    """
    单行短字幕 + 尽量不漂移版。

    关键思路：
    - 不能像上一版那样完全不拆，否则一条字幕太长，占满屏幕；
    - 也不能在一个很长 ASR 段里拆太多，否则会出现“段内慢慢偏移”；
    - 所以这里只在 ASR segment 自身时间范围内拆短句，并严格锚定父 segment 的 start/end。

    独立字幕生成现在会先把音频按短窗口 ASR，所以每个父 segment 通常不会太长，
    这个拆分只负责显示友好，不再承担长音频校准。
    """
    out = []
    last_end = 0.0

    for s_data in segments or []:
        try:
            parent_start = float(s_data.get("start", 0))
            parent_end = float(s_data.get("end", 0))
            text = _clean_subtitle_text(s_data.get("text", ""))
        except Exception:
            continue

        if not text or parent_end <= parent_start + 0.08:
            continue

        # word-level timestamp 已经是短字幕，不再按字数重新分配时间，避免再次造成错位。
        if s_data.get("_word_ts"):
            parent_start = max(parent_start, last_end)
            parent_end = max(parent_end, parent_start + 0.20)
            out.append({"start": parent_start, "end": parent_end, "text": _wrap_subtitle_lines(text)})
            last_end = parent_end
            continue

        parent_start = max(parent_start, last_end)
        parent_end = max(parent_end, parent_start + 0.25)
        parent_dur = parent_end - parent_start

        # 短字幕直接保留，保持单行。
        if len(text) <= max_caption_chars and parent_dur <= max_caption_duration + 0.6:
            out.append({"start": parent_start, "end": parent_end, "text": _wrap_subtitle_lines(text)})
            last_end = parent_end
            continue

        parts = _split_text_for_subtitle(text, max_chars=max_caption_chars)
        if not parts:
            continue

        # 如果父段很短，文字又长，只能分成有限条，避免字幕疯狂跳。
        max_parts_by_time = max(1, int(parent_dur / 0.75))
        if len(parts) > max_parts_by_time:
            merged = []
            buf = ""
            for part in parts:
                if not buf:
                    buf = part
                elif len(buf) + len(part) <= max_caption_chars + 4 or len(merged) + 1 >= max_parts_by_time:
                    buf += part
                else:
                    merged.append(buf)
                    buf = part
            if buf:
                merged.append(buf)
            parts = merged[:max_parts_by_time]

        total_weight = sum(max(1, len(x)) for x in parts)
        cursor = parent_start
        for i, part in enumerate(parts):
            if i == len(parts) - 1:
                end = parent_end
            else:
                weight = max(1, len(part)) / max(1, total_weight)
                dur = parent_dur * weight
                dur = max(0.55, min(max_caption_duration, dur))
                end = min(parent_end, cursor + dur)

            if end <= cursor + 0.12:
                end = min(parent_end, cursor + 0.55)
            if end <= cursor + 0.08:
                continue

            out.append({"start": cursor, "end": end, "text": _wrap_subtitle_lines(part)})
            cursor = end + 0.01
            if cursor >= parent_end - 0.08:
                break

        last_end = max(last_end, parent_end)

    # 最后再防重叠、去空。
    cleaned = []
    last_end = 0.0
    for item in out:
        s0 = max(float(item["start"]), last_end)
        e0 = max(float(item["end"]), s0 + 0.2)
        txt = _clean_subtitle_text(item.get("text", ""))
        if not txt:
            continue
        cleaned.append({"start": s0, "end": e0, "text": txt})
        last_end = e0
    return cleaned


def write_srt_segments_raw(segments, out_path):
    """
    按现有 start/end 写入 SRT。

    这里允许做两个“不会破坏主时间轴”的显示层修复：
    1. 少标点输出，避免大模型把逗号句号加得太密；
    2. 合并单字/极短碎片，避免“填进 / 去”这种需要手工处理的字幕。
    """
    segments = repair_short_subtitle_fragments(segments, max_chars=22, max_gap=0.28)
    srt_txt = ""
    out_idx = 1
    for s_data in segments or []:
        try:
            start = float(s_data.get("start", 0))
            end = float(s_data.get("end", 0))
            text = _finalize_subtitle_text(s_data.get("text", ""))
        except Exception:
            continue
        if not text or end <= start:
            continue
        srt_txt += (
            f"{out_idx}\n"
            f"{format_srt_time(start)} --> {format_srt_time(end)}\n"
            f"{text}\n\n"
        )
        out_idx += 1

    with open(out_path, "w", encoding="utf-8") as sf_out:
        sf_out.write(srt_txt)


def write_srt_from_segments(segments, out_path):
    # ASR 原始结果可能是一整大段，先拆成适合显示的短字幕。
    # 注意：LLM 润色后的字幕不要再走这个函数，应该用 write_srt_segments_raw()。
    segments = normalize_srt_segments_for_display(segments)
    write_srt_segments_raw(segments, out_path)


def parse_srt_timecode(value):
    """把 00:00:01,234 转成秒。"""
    value = str(value or "").strip().replace(".", ",")
    try:
        hms, ms = value.split(",", 1)
        h, m, sec = hms.split(":")
        return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms[:3].ljust(3, "0")) / 1000.0
    except Exception:
        return 0.0


def read_srt_to_segments(srt_path):
    """读取已有 SRT，返回 [{start,end,text}]，用于只重新润色字幕。"""
    if not os.path.exists(srt_path):
        return []
    with open(srt_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read().replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
    out = []
    for block in blocks:
        lines = [x.strip() for x in block.split("\n") if x.strip()]
        if not lines:
            continue
        time_line = None
        text_start_idx = 0
        for i, line in enumerate(lines):
            if "-->" in line:
                time_line = line
                text_start_idx = i + 1
                break
        if not time_line:
            continue
        left, right = [x.strip() for x in time_line.split("-->", 1)]
        text = " ".join(lines[text_start_idx:]).strip()
        if not text:
            continue
        start = parse_srt_timecode(left)
        end = parse_srt_timecode(right)
        if end > start:
            out.append({"start": start, "end": end, "text": text})
    return out
