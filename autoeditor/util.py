"""通用小工具：进度条 HTML、时间戳、原子写 JSON、结构化结果类型、字幕文本纯函数。"""
from __future__ import annotations

import json
import os
import time





def now_text():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


class JobCancelled(Exception):
    """后台任务被取消：由 PersistentProgress / FFmpeg 进度循环中的取消检查抛出。"""


class AnalysisResult:
    """run_ai_analysis 的结构化返回值。

    仍然可以 `text, path = run_ai_analysis(...)` 解包（兼容旧调用方），
    但后台任务判断成败应看 ok / xml_ok / mp4_ok / srt_ok，
    不要再靠匹配「✅ AI XML 生成成功」这类中文提示语。
    """

    __slots__ = ("text", "path", "ok", "xml_ok", "mp4_ok", "srt_ok", "preview")

    def __init__(self, text, path=None, ok=True, xml_ok=False, mp4_ok=False, srt_ok=False, preview=False):
        self.text = text
        self.path = path
        self.ok = ok
        self.xml_ok = xml_ok
        self.mp4_ok = mp4_ok
        self.srt_ok = srt_ok
        self.preview = preview

    def __iter__(self):
        yield self.text
        yield self.path

    def __getitem__(self, idx):
        return (self.text, self.path)[idx]

    def __repr__(self):
        return (f"AnalysisResult(ok={self.ok}, xml_ok={self.xml_ok}, mp4_ok={self.mp4_ok}, "
                f"srt_ok={self.srt_ok}, path={self.path!r})")


def _join_caption_text(prev, nxt):
    prev = str(prev or "")
    nxt = str(nxt or "")
    if not prev:
        return nxt
    if not nxt:
        return prev
    if prev[-1].isascii() and prev[-1].isalnum() and nxt[0].isascii() and nxt[0].isalnum():
        return prev + " " + nxt
    return prev + nxt


def _clean_subtitle_text(text):
    text = str(text or "").replace("\r", " ").replace("\n", " ").strip()
    # 合并多余空白，避免一整段文字在播放器里挤成奇怪格式。
    return " ".join(text.split())


def _strip_for_subtitle_compare(text):
    """用于判断 LLM 是否把字幕改偏：去掉空白和常见标点，只比较主体文字。"""
    import re
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。！？、；：,.!?;:'\"“”‘’（）()【】\[\]《》<>\-—…~·`|/\\]", "", text)
    return text.lower()


def make_progress_html(percent, title, detail=""):
    percent = max(0, min(100, int(percent)))
    # 避免把超长 FFmpeg 日志每次塞进 HTML，浏览器会非常卡。
    detail = str(detail or "")
    if len(detail) > 5000:
        detail = detail[:2500] + "\n...\n[中间日志已省略，完整内容请看运行日志/状态文件]\n...\n" + detail[-2000:]
    return f"""
<div style="border:1px solid #333;border-radius:8px;padding:12px;background:#111;color:#eee;">
  <div style="font-weight:700;margin-bottom:8px;">{title} - {percent}%</div>
  <div style="height:18px;background:#333;border-radius:9px;overflow:hidden;">
    <div style="height:100%;width:{percent}%;background:#22c55e;transition:width .4s;"></div>
  </div>
  <div style="margin-top:8px;color:#aaa;font-size:13px;white-space:pre-wrap;">{detail}</div>
</div>
"""


def read_text_tail(path, max_chars=12000):
    try:
        if not os.path.exists(path):
            return ""
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = f.read()
        return data[-max_chars:]
    except Exception as e:
        return f"<读取日志失败: {e}>"
