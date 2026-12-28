"""媒体信息：时长、分辨率、帧率（ffprobe）与音轨探测。"""
from __future__ import annotations

import json
import subprocess



from .config import (
    FFPROBE_BIN,
)


def get_video_duration(video_path):
    try:
        cmd = [
            FFPROBE_BIN,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        return float(result.stdout.strip())
    except Exception:
        return 100.0


def get_video_metadata(video_path):
    """
    自动识别原视频：宽、高、帧率。
    """
    default = {
        "width": 1920,
        "height": 1080,
        "fps_val": 30.0,
        "ok": False,
        "error": ""
    }

    try:
        cmd = [
            FFPROBE_BIN,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate",
            "-of", "json",
            video_path
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if result.returncode != 0:
            default["error"] = result.stderr
            return default

        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        if not streams:
            default["error"] = "ffprobe 没有读取到视频流"
            return default

        stream = streams[0]
        width = int(stream.get("width") or 1920)
        height = int(stream.get("height") or 1080)

        def _parse_rate(rate_raw, fallback=30.0):
            try:
                if not rate_raw:
                    return fallback
                if "/" in rate_raw:
                    num, den = rate_raw.split("/")
                    num = float(num)
                    den = float(den)
                    return num / den if den else fallback
                return float(rate_raw)
            except Exception:
                return fallback

        avg_fps = _parse_rate(stream.get("avg_frame_rate", "30/1"), 30.0)
        r_fps = _parse_rate(stream.get("r_frame_rate", "30/1"), avg_fps)
        # 录屏素材经常是 VFR：avg_frame_rate 可能是 44.x，但 r_frame_rate / tbr 是 60。
        # 时间线和导出统一使用 r_frame_rate，更接近剪辑软件看到的时间基准。
        fps_val = r_fps if 1 <= r_fps <= 120 else avg_fps

        return {
            "width": width,
            "height": height,
            "fps_val": fps_val,
            "avg_fps": avg_fps,
            "r_fps": r_fps,
            "ok": True,
            "error": ""
        }

    except Exception as e:
        default["error"] = str(e)
        return default


def resolve_export_resolution(input_path, width, height, auto_resolution):
    """
    如果 auto_resolution=True，就使用原视频分辨率。
    否则使用用户自定义 Width / Height。

    注意：这个函数只负责分辨率，不要引用 AI VAD 的 speech_timestamps / progress。
    之前 AI 预览和 AI 导出失效，就是因为这里误引用了 speech_timestamps。
    """
    if auto_resolution:
        meta = get_video_metadata(input_path)
        if meta["ok"]:
            return int(meta["width"]), int(meta["height"]), (
                f"📐 自动识别原片分辨率: {meta['width']}x{meta['height']}"
            )

        return int(width), int(height), (
            f"⚠️ 自动识别分辨率失败，已回退到自定义分辨率: {int(width)}x{int(height)}\n"
            f"ffprobe 错误: {meta['error']}"
        )

    return int(width), int(height), f"📐 使用自定义分辨率: {int(width)}x{int(height)}"


def has_audio_stream(input_path):
    try:
        cmd = [
            FFPROBE_BIN,
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            input_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return bool(result.stdout.strip())
    except Exception:
        return True
