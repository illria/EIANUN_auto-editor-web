"""FFmpeg 渲染：进度解析、concatdec_select 渲染、导出流程、编码器探测。"""
from __future__ import annotations

import os
import select
import subprocess
import tempfile
import time
import uuid

import gradio as gr
import xml.etree.ElementTree as ET
from .timeline import (
    MERGE_GAP_SEC,
)
from .xml_export import (
    parse_keep_segments_from_premiere_xml,
)


from .config import (
    AUTO_EDITOR_TEMP_DIR,
    FFMPEG_BIN,
    LOCAL_TMP_DIR,
    NAS_INPUT_DIR,
    NAS_OUTPUT_DIR,
    VAAPI_DEVICE,
    VAAPI_DRIVER_NAME,
    get_auto_editor_bin,
    log,
)
from .media import (
    get_video_duration,
    get_video_metadata,
    has_audio_stream,
    resolve_export_resolution,
)
from .util import (
    JobCancelled,
    make_progress_html,
    read_text_tail,
)


def generate_preview(selected_file, margin_l, margin_r, threshold, stream):
    if not selected_file or "❌" in selected_file or "📂" in selected_file:
        return "<div style='color:red;'>请先选择视频文件</div>"

    ae_bin = get_auto_editor_bin()
    if ae_bin is None:
        return (
            "<div style='color:red;'>"
            "找不到 auto-editor。请确认存在：/opt/auto-editor-web/venv/bin/auto-editor"
            "</div>"
        )

    input_path = os.path.join(NAS_INPUT_DIR, selected_file)
    tmp_xml = os.path.join(LOCAL_TMP_DIR, "preview_temp.xml")

    if os.path.exists(tmp_xml):
        os.remove(tmp_xml)

    cmd = [
        ae_bin,
        input_path,
        "--edit", f"audio:threshold={threshold}dB,stream={stream}",
        "--margin", f"{margin_l}s,{margin_r}s",
        "--export", "premiere",
        "-o", tmp_xml
    ]

    try:
        process = subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if not os.path.exists(tmp_xml):
            return (
                f"<div style='color:red;'>预览失败: XML文件未生成。<br>"
                f"执行命令: {' '.join(cmd)}<br>"
                f"引擎日志: {process.stderr}</div>"
            )

        keep_segments = []
        tree = ET.parse(tmp_xml)
        root = tree.getroot()

        for clipitem in root.iter("clipitem"):
            try:
                in_elem = clipitem.find("in")
                out_elem = clipitem.find("out")

                if in_elem is None or out_elem is None:
                    continue

                in_text = in_elem.text
                if in_text == "-1":
                    continue

                in_frame = float(in_text)
                out_frame = float(out_elem.text)

                fps = 30.0
                rate = clipitem.find(".//timebase")
                if rate is not None:
                    fps = float(rate.text)

                start_sec = in_frame / fps
                end_sec = out_frame / fps
                keep_segments.append((round(start_sec, 2), round(end_sec, 2)))

            except Exception:
                continue

        keep_segments = sorted(list(set(keep_segments)))

        if os.path.exists(tmp_xml):
            os.remove(tmp_xml)

        total_duration = get_video_duration(input_path)
        if total_duration <= 0:
            total_duration = keep_segments[-1][1] if keep_segments else 100

        if not keep_segments:
            return (
                "<div style='color:#ff4d4f; padding: 10px; border: 1px solid #ff4d4f; "
                "border-radius: 5px; text-align: center;'>"
                "✂️ 所有的画面都被剪掉了！"
                "(视频可能完全无声，或者 Threshold 设置得太高)"
                "</div>"
            )

        html_str = (
            '<div style="margin-bottom: 10px; font-weight: bold; color: #555;">'
            '时间轴预览 (蓝色: 保留 | 红色: 删除)'
            '</div>'
            '<div style="position: relative; width: 100%; height: 50px; '
            'background-color: #ff4d4f; border-radius: 6px; overflow: hidden; '
            'box-shadow: inset 0 0 5px rgba(0,0,0,0.2);">'
        )

        kept_time = 0

        for start, end in keep_segments:
            kept_time += (end - start)
            left_pct = (start / total_duration) * 100
            width_pct = ((end - start) / total_duration) * 100

            html_str += (
                f'<div style="position: absolute; left: {left_pct}%; '
                f'width: {width_pct}%; height: 100%; background-color: #1890ff;"></div>'
            )

        html_str += "</div>"

        cut_time = total_duration - kept_time
        save_pct = (cut_time / total_duration) * 100 if total_duration > 0 else 0

        html_str += (
            f"<div style='margin-top: 8px; font-size: 14px;'>"
            f"⏱️ 原时长: <b>{total_duration:.1f}s</b> | "
            f"✂️ 自动剪掉: <b>{cut_time:.1f}s</b> "
            f"(省去 {save_pct:.1f}% 的废片)</div>"
        )

        return html_str

    except subprocess.CalledProcessError as e:
        return (
            f"<div style='color:red;'>预览生成失败:<br>"
            f"执行命令: {' '.join(cmd)}<br>"
            f"STDERR:<br>{e.stderr}</div>"
        )

    except Exception as e:
        return f"<div style='color:red;'>预览生成未知错误: {str(e)}</div>"


def run_process_with_progress(cmd, output_path, res_msg, selected_file, export_as, input_path, progress=None):
    """
    用 Popen 运行 auto-editor，同时给 Gradio 页面持续 yield 估算进度。
    主要用于 XML / FCPXML 导出。Media File 现在走 FFmpeg 渲染管线。
    """
    os.makedirs(AUTO_EDITOR_TEMP_DIR, exist_ok=True)

    duration = get_video_duration(input_path)
    is_media = not ("xml" in export_as.lower() or "fcpxml" in export_as.lower())
    expected_seconds = max(30.0, duration * (1.3 if is_media else 0.35))
    start = time.monotonic()

    stdout_log = tempfile.NamedTemporaryFile(delete=False, suffix=".stdout.log")
    stderr_log = tempfile.NamedTemporaryFile(delete=False, suffix=".stderr.log")
    stdout_path = stdout_log.name
    stderr_path = stderr_log.name
    stdout_log.close()
    stderr_log.close()

    log("========== run_auto_editor called ==========")
    log(f"selected_file={selected_file}, export_as={export_as}")
    log("准备执行 auto-editor 命令: " + " ".join(cmd))

    if progress:
        progress(0.03, desc="准备执行 auto-editor")

    detail = (
        f"{res_msg}\n"
        f"文件: {selected_file}\n"
        f"导出类型: {export_as}\n"
        f"输出: {output_path}\n"
        f"说明: 这是估算进度，真实完成以进程结束为准。"
    )
    yield None, "🚀 已启动导出任务...\n\n" + detail, make_progress_html(3, "准备导出", detail)

    with open(stdout_path, "w", encoding="utf-8", errors="replace") as out_f, \
         open(stderr_path, "w", encoding="utf-8", errors="replace") as err_f:
        process = subprocess.Popen(
            cmd,
            stdout=out_f,
            stderr=err_f,
            text=True
        )

        last_emit = 0
        while True:
            rc = process.poll()
            elapsed = time.monotonic() - start

            if rc is not None:
                break

            estimated = min(95, 5 + int((elapsed / expected_seconds) * 90))

            if progress:
                progress(estimated / 100.0, desc=f"auto-editor 正在处理 {estimated}%")

            if elapsed - last_emit >= 1.5:
                last_emit = elapsed
                running_detail = (
                    f"{res_msg}\n"
                    f"文件: {selected_file}\n"
                    f"导出类型: {export_as}\n"
                    f"运行时间: {elapsed:.1f}s\n"
                    f"输出: {output_path}\n"
                    f"说明: 这是估算进度。"
                )
                yield None, (
                    "⏳ auto-editor 正在导出...\n\n"
                    f"{running_detail}\n\n"
                    f"执行命令:\n{' '.join(cmd)}"
                ), make_progress_html(estimated, "导出中", running_detail)

            time.sleep(0.5)

    rc = process.returncode
    stdout_text = read_text_tail(stdout_path)
    stderr_text = read_text_tail(stderr_path)

    try:
        os.remove(stdout_path)
        os.remove(stderr_path)
    except Exception:
        pass

    elapsed = time.monotonic() - start
    log(f"auto-editor returncode={rc}, elapsed={elapsed:.1f}s, output_path={output_path}")

    if rc != 0:
        fail_detail = (
            f"{res_msg}\n"
            f"运行时间: {elapsed:.1f}s\n"
            f"执行命令:\n{' '.join(cmd)}\n\n"
            f"STDOUT:\n{stdout_text}\n\n"
            f"STDERR:\n{stderr_text}"
        )
        if progress:
            progress(1.0, desc="导出失败")
        yield None, "❌ 处理失败。\n\n" + fail_detail, make_progress_html(100, "导出失败", fail_detail)
        return

    if not os.path.exists(output_path):
        fail_detail = (
            f"{res_msg}\n"
            f"命令执行完了，但没有找到输出文件。\n"
            f"预期输出路径:\n{output_path}\n\n"
            f"执行命令:\n{' '.join(cmd)}\n\n"
            f"STDOUT:\n{stdout_text}\n\n"
            f"STDERR:\n{stderr_text}"
        )
        if progress:
            progress(1.0, desc="未找到输出文件")
        yield None, "❌ 命令执行完了，但没有找到输出文件。\n\n" + fail_detail, make_progress_html(100, "未找到输出文件", fail_detail)
        return

    success_detail = (
        f"{res_msg}\n"
        f"运行时间: {elapsed:.1f}s\n"
        f"🎯 文件已直接存入 NAS:\n{output_path}"
    )

    if progress:
        progress(1.0, desc="导出完成")

    yield output_path, "✅ 处理成功！\n" + success_detail, make_progress_html(100, "导出完成", success_detail)


def get_ffmpeg_encoders_text():
    try:
        result = subprocess.run(
            [FFMPEG_BIN, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return (result.stdout or "") + "\n" + (result.stderr or "")
    except Exception as e:
        log(f"读取 ffmpeg encoders 失败: {e}")
        return ""


def get_available_video_codecs():
    """
    MP4 最终由 FFmpeg 直接渲染，不再把硬件编码器交给 auto-editor。
    你的系统已经验证 h264_vaapi + iHD + /dev/dri/renderD128 可用，所以优先 VAAPI。
    QSV 编码器虽然存在，但你当前环境的 QSV device 初始化失败，因此不作为默认选项。
    """
    encoders = get_ffmpeg_encoders_text()
    choices = []
    for codec in ["h264_vaapi", "hevc_vaapi", "libx264", "libx265"]:
        if codec in encoders:
            choices.append(codec)
    if "libx264" not in choices:
        choices.append("libx264")
    return choices


def get_default_video_codec():
    choices = get_available_video_codecs()
    if "h264_vaapi" in choices and os.path.exists(VAAPI_DEVICE):
        return "h264_vaapi"
    return "libx264"


def ffmpeg_color_value(color):
    if not color:
        return "black"
    color = str(color).strip()
    if color.startswith("#") and len(color) == 7:
        return "0x" + color[1:]
    return color


CHUNK_SEGMENT_COUNT = 1


KEEP_FAILED_CHUNKS = False


def video_encoder_args(video_codec):
    # 你的机器已验证 iHD + h264_vaapi 可用；QP 20 比 24 更接近原片观感。
    if video_codec == "h264_vaapi":
        return ["-c:v", "h264_vaapi", "-qp", "20", "-profile:v", "high", "-bf", "0"]
    if video_codec == "hevc_vaapi":
        return ["-c:v", "hevc_vaapi", "-qp", "24", "-profile:v", "main"]
    # QSV 在你的环境里曾经初始化失败，保留兜底但不建议默认使用。
    if video_codec == "h264_qsv":
        return ["-c:v", "h264_qsv", "-global_quality", "25", "-look_ahead", "0"]
    if video_codec == "hevc_qsv":
        return ["-c:v", "hevc_qsv", "-global_quality", "28", "-look_ahead", "0"]
    if video_codec == "libx265":
        return ["-c:v", "libx265", "-preset", "fast", "-crf", "24"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]


def _run_ffmpeg_progress(cmd, env, total_out_sec, progress=None, progress_base=0, progress_span=100, desc_prefix="FFmpeg"):
    """运行 FFmpeg，并从 -progress pipe:1 读取进度。"""
    stderr_log = tempfile.NamedTemporaryFile(delete=False, suffix=".ffmpeg.stderr.log", dir=AUTO_EDITOR_TEMP_DIR)
    stderr_path = stderr_log.name
    stderr_log.close()

    start = time.monotonic()
    stdout_lines = []

    with open(stderr_path, "w", encoding="utf-8", errors="replace") as err_f:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=err_f,
            text=True,
            bufsize=1,
            env=env
        )

        last_emit = 0.0
        last_percent = int(progress_base)
        last_stdout_time = time.monotonic()

        while True:
            rc = process.poll()
            elapsed = time.monotonic() - start

            # 取消检查：JobQueue 的 cancel_event 置位后立刻杀掉 ffmpeg 并抛 JobCancelled。
            _cancel_ev = getattr(progress, "cancel_event", None)
            if rc is None and _cancel_ev is not None and _cancel_ev.is_set():
                try:
                    process.kill()
                    process.wait(timeout=5)
                except Exception:
                    pass
                try:
                    os.remove(stderr_path)
                except Exception:
                    pass
                raise JobCancelled(f"{desc_prefix} 已取消")

            line = ""
            if process.stdout:
                try:
                    ready, _, _ = select.select([process.stdout], [], [], 0.5)
                    if ready:
                        line = process.stdout.readline()
                except Exception:
                    try:
                        line = process.stdout.readline()
                    except Exception:
                        line = ""

            if line:
                last_stdout_time = time.monotonic()
                stdout_lines.append(line)
                stripped = line.strip()
                if stripped.startswith("out_time_ms="):
                    try:
                        out_us = int(stripped.split("=", 1)[1])
                        done_sec = out_us / 1000000.0
                        pct = progress_base + int(min(1.0, done_sec / max(0.1, total_out_sec)) * progress_span)
                        last_percent = max(int(progress_base), min(98, pct))
                    except Exception:
                        pass
                elif stripped == "progress=end":
                    last_percent = max(last_percent, min(98, int(progress_base + progress_span)))

            if progress and elapsed - last_emit >= 1.0:
                last_emit = elapsed
                progress(last_percent / 100.0, desc=f"{desc_prefix} {last_percent}%")

            if rc is not None:
                if process.stdout:
                    try:
                        rest = process.stdout.read()
                        if rest:
                            stdout_lines.append(rest)
                    except Exception:
                        pass
                break

            if progress and time.monotonic() - last_stdout_time > 20 and elapsed - last_emit >= 1.0:
                last_emit = elapsed
                progress(min(0.98, last_percent / 100.0), desc=f"{desc_prefix} 正在封装/等待 NAS 写入 {last_percent}%")

    elapsed = time.monotonic() - start
    stderr_text = read_text_tail(stderr_path)
    stdout_text = "".join(stdout_lines)[-12000:]
    try:
        os.remove(stderr_path)
    except Exception:
        pass
    return process.returncode, stdout_text, stderr_text, elapsed


def ffmpeg_render_once(input_path, output_path, segments, width, height, bg_color, video_codec, audio_codec, progress=None, progress_base=25, progress_span=70):
    """
    快速低内存 MP4 渲染：concat demuxer + concatdec_select。

    为什么改成这个：
    - 逐段 chunk 精确渲染太慢，345 段会跑到天荒地老。
    - 大型 trim/concat filter 会 OOM。
    - 普通 ffconcat inpoint/outpoint 会把关键帧预滚也带进来，造成音画/字幕错位。
    - concat demuxer + -segment_time_metadata 1 + concatdec_select 可以流式读取，
      只保留 inpoint/outpoint 范围内的帧/采样，既快又省内存。
    """
    os.makedirs(AUTO_EDITOR_TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    clean_segments = []
    for s, e in segments:
        try:
            s = max(0.0, float(s))
            e = float(e)
            if e - s > 0.02:
                clean_segments.append((s, e))
        except Exception:
            continue

    if not clean_segments:
        return 99, "", "没有可渲染的 AI 片段", 0.0, ""

    # 合并非常近的切点，避免 VAD 把一句话切成大量 0.x 秒小段，影响速度和可读性。
    merged = []
    for s, e in clean_segments:
        if not merged or s > merged[-1][1] + MERGE_GAP_SEC:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    clean_segments = [(float(s), float(e)) for s, e in merged]

    # 不再先删旧成品：先渲染到同目录的隐藏临时文件，成功后再 os.replace 覆盖。
    # 失败时旧文件还在，也不会留下半截的正式文件。
    out_dir = os.path.dirname(output_path) or "."
    tmp_output_path = os.path.join(
        out_dir,
        f".{os.path.basename(output_path)}.part-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )

    total_out_sec = max(0.1, sum(max(0.0, e - s) for s, e in clean_segments))
    audio = has_audio_stream(input_path)
    audio_codec_to_use = "aac" if audio_codec == "copy" else audio_codec

    width = int(width)
    height = int(height)
    if width % 2:
        width += 1
    if height % 2:
        height += 1

    is_vaapi = video_codec in ["h264_vaapi", "hevc_vaapi"]
    out_format = "nv12" if is_vaapi else "yuv420p"
    color = ffmpeg_color_value(bg_color)

    # 输出帧率跟随源素材（以前固定 fps=60，30fps 素材白白多编一倍帧）。
    try:
        _src_meta = get_video_metadata(input_path)
        out_fps = float(_src_meta.get("fps_val") or 30.0) if _src_meta.get("ok") else 30.0
    except Exception:
        out_fps = 30.0
    if out_fps <= 0 or out_fps > 120:
        out_fps = 30.0

    fd, concat_path = tempfile.mkstemp(prefix="ai_segments_", suffix=".ffconcat", dir=AUTO_EDITOR_TEMP_DIR)
    os.close(fd)
    fd, filter_path = tempfile.mkstemp(prefix="ai_stream_filter_", suffix=".txt", dir=AUTO_EDITOR_TEMP_DIR)
    os.close(fd)

    try:
        with open(concat_path, "w", encoding="utf-8") as f:
            f.write("ffconcat version 1.0\n")
            safe_input = os.path.abspath(input_path).replace("'", "'\\''")
            for s, e in clean_segments:
                f.write(f"file '{safe_input}'\n")
                f.write(f"inpoint {s:.6f}\n")
                f.write(f"outpoint {e:.6f}\n")

        # concatdec_select 会过滤掉 inpoint 前后的关键帧预滚。
        # 关键修复：不要再用 setpts=N/(60*TB) 按“帧数量”重建视频时间轴。
        # 长时间 Mac/录屏 VFR 素材里，实际帧间隔不一定严格等于 1/60；
        # 用 N/60 会让视频时长按帧数累计，音频却按采样数累计，片段多/时长长时就会逐渐音画不同步。
        # 这里改为先保留 concat demuxer 选中片段的真实 PTS，再用源素材帧率做最终显示帧率，
        # 音频也保留 PTS 并用 aresample async 拉齐，优先保证音画同步。
        video_chain = (
            "[0:v]select=concatdec_select,"
            "setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={color},"
            "setsar=1,"
            f"fps={out_fps:.3f},"
            f"format={out_format}"
        )
        if is_vaapi:
            video_chain += ",hwupload[outv]"
        else:
            video_chain += "[outv]"

        lines = [video_chain]
        if audio:
            lines.append("[0:a]aselect=concatdec_select,asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0[outa]")

        with open(filter_path, "w", encoding="utf-8") as f:
            f.write(";\n".join(lines))

        env = os.environ.copy()
        if is_vaapi:
            env["LIBVA_DRIVER_NAME"] = VAAPI_DRIVER_NAME

        cmd = [
            FFMPEG_BIN,
            "-y",
            "-hide_banner",
            "-loglevel", "warning",
            "-copyts",
            "-vsync", "0",
        ]
        if is_vaapi:
            cmd.extend(["-vaapi_device", VAAPI_DEVICE])

        cmd.extend([
            "-f", "concat",
            "-safe", "0",
            "-segment_time_metadata", "1",
            "-i", concat_path,
            "-filter_complex_script", filter_path,
            "-map", "[outv]",
        ])
        if audio:
            cmd.extend(["-map", "[outa]"])

        cmd.extend(video_encoder_args(video_codec))
        if audio:
            cmd.extend(["-c:a", audio_codec_to_use, "-b:a", "192k"])

        cmd.extend([
            "-shortest",
            "-movflags", "+faststart",
            "-progress", "pipe:1",
            "-nostats",
            tmp_output_path
        ])

        log("准备执行 FFmpeg 流式 concatdec_select 渲染命令: " + " ".join(cmd))
        rc, out_text, err_text, elapsed = _run_ffmpeg_progress(
            cmd,
            env=env,
            total_out_sec=total_out_sec,
            progress=progress,
            progress_base=progress_base,
            progress_span=progress_span,
            desc_prefix="FFmpeg 流式渲染"
        )

        if rc != 0:
            return rc, out_text[-12000:], err_text[-12000:], elapsed, " ".join(cmd)

        if not os.path.exists(tmp_output_path) or os.path.getsize(tmp_output_path) < 1024:
            return (
                98,
                out_text[-12000:],
                (err_text + f"\nFFmpeg 返回成功，但输出文件不存在或过小: {tmp_output_path}")[-12000:],
                elapsed,
                " ".join(cmd)
            )

        # 渲染成功：原子替换到正式路径（同目录 rename）。
        os.replace(tmp_output_path, output_path)

        if progress:
            progress(1.0, desc="MP4 渲染完成")

        return (
            0,
            out_text[-12000:] + f"\nMP4 已直接写入 NAS: {output_path}\n渲染方式: concat demuxer + concatdec_select 同步修复版；视频按真实 PTS 对齐后转 {out_fps:.3f}fps，音频 aresample async 拉齐。",
            err_text[-12000:],
            elapsed,
            " ".join(cmd)
        )

    finally:
        for fp in [concat_path, filter_path, tmp_output_path]:
            try:
                if fp and os.path.exists(fp):
                    os.remove(fp)
            except Exception:
                pass


def run_media_export_with_ffmpeg(
    ae_bin,
    input_path,
    output_path,
    selected_file,
    margin_l,
    margin_r,
    threshold,
    stream,
    width,
    height,
    auto_resolution,
    bg_color,
    video_codec,
    audio_codec,
    res_msg,
    progress=None
):
    """
    Media File 专用：
    1. 用 auto-editor 只分析剪辑点，导出临时 Premiere XML。
    2. 解析保留片段。
    3. 用 FFmpeg 直接渲染 MP4，这样可以使用 h264_qsv 等 FFmpeg 硬件编码器。
    """
    os.makedirs(AUTO_EDITOR_TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if progress:
        progress(0.03, desc="准备分析剪辑点")

    tmp_xml = os.path.join(
        AUTO_EDITOR_TEMP_DIR,
        f"segments_{os.getpid()}_{int(time.time() * 1000)}.xml"
    )

    analyze_cmd = [
        ae_bin,
        input_path,
        "--edit", f"audio:threshold={threshold}dB,stream={stream}",
        "--margin", f"{margin_l}s,{margin_r}s",
        "--export", "premiere",
        "-o", tmp_xml
    ]

    start = time.monotonic()
    detail = (
        f"{res_msg}\n"
        f"文件: {selected_file}\n"
        f"导出类型: Media File / FFmpeg 直接渲染\n"
        f"视频编码: {video_codec}\n"
        f"输出: {output_path}\n"
        f"阶段: auto-editor 正在分析剪辑点"
    )
    yield None, "🚀 已启动视频导出...\n\n" + detail, make_progress_html(3, "分析剪辑点", detail)

    log("准备执行 auto-editor 剪辑点分析命令: " + " ".join(analyze_cmd))
    process = subprocess.Popen(analyze_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    last_emit = 0
    while True:
        rc = process.poll()
        elapsed = time.monotonic() - start
        if rc is not None:
            break
        pct = min(20, 3 + int(elapsed / max(10.0, get_video_duration(input_path) * 0.2) * 17))
        if progress:
            progress(pct / 100.0, desc=f"分析剪辑点 {pct}%")
        if elapsed - last_emit >= 1.5:
            last_emit = elapsed
            running = detail + f"\n运行时间: {elapsed:.1f}s"
            yield None, "⏳ 正在分析剪辑点...\n\n" + running, make_progress_html(pct, "分析剪辑点", running)
        time.sleep(0.3)

    stdout_text, stderr_text = process.communicate()
    if process.returncode != 0 or not os.path.exists(tmp_xml):
        elapsed = time.monotonic() - start
        fail_detail = (
            f"{res_msg}\n"
            f"运行时间: {elapsed:.1f}s\n"
            f"执行命令:\n{' '.join(analyze_cmd)}\n\n"
            f"STDOUT:\n{stdout_text}\n\n"
            f"STDERR:\n{stderr_text}"
        )
        if progress:
            progress(1.0, desc="剪辑点分析失败")
        yield None, "❌ 视频导出失败：auto-editor 剪辑点分析失败。\n\n" + fail_detail, make_progress_html(100, "分析失败", fail_detail)
        return

    try:
        segments = parse_keep_segments_from_premiere_xml(tmp_xml)
    except Exception as e:
        segments = []
        stderr_text = str(e)

    try:
        os.remove(tmp_xml)
    except Exception:
        pass

    if not segments:
        fail_detail = (
            f"{res_msg}\n"
            "没有解析到可保留片段。可能是视频完全无声、Threshold 太高，或 auto-editor XML 格式异常。\n"
            f"auto-editor STDERR:\n{stderr_text}"
        )
        if progress:
            progress(1.0, desc="无可导出片段")
        yield None, "❌ 没有可导出的片段。\n\n" + fail_detail, make_progress_html(100, "无片段", fail_detail)
        return

    output_duration = sum(e - s for s, e in segments)
    render_detail = (
        f"{res_msg}\n"
        f"文件: {selected_file}\n"
        f"保留片段数: {len(segments)}\n"
        f"成片预计时长: {output_duration:.1f}s\n"
        f"视频编码: {video_codec}\n"
        f"输出: {output_path}\n"
        f"阶段: FFmpeg 正在渲染 MP4"
    )
    yield None, "🎬 剪辑点分析完成，开始渲染 MP4...\n\n" + render_detail, make_progress_html(24, "开始渲染", render_detail)

    codecs_to_try = [video_codec]
    if video_codec in ["h264_qsv", "hevc_qsv", "h264_vaapi", "hevc_vaapi"]:
        codecs_to_try.append("libx264")

    last_error = ""
    used_codec = video_codec
    for attempt_idx, codec in enumerate(codecs_to_try):
        if attempt_idx > 0:
            fallback_detail = (
                f"⚠️ {video_codec} 渲染失败，自动回退到 libx264 CPU 编码。\n"
                f"失败原因:\n{last_error[-2500:]}\n\n"
                f"继续输出: {output_path}"
            )
            yield None, fallback_detail, make_progress_html(30, "回退 CPU 编码", fallback_detail)

        rc, out_text, err_text, elapsed_render, ffmpeg_cmd = ffmpeg_render_once(
            input_path=input_path,
            output_path=output_path,
            segments=segments,
            width=width,
            height=height,
            bg_color=bg_color,
            video_codec=codec,
            audio_codec=audio_codec,
            progress=progress,
            progress_base=30 if attempt_idx > 0 else 25,
            progress_span=65
        )
        used_codec = codec

        if rc == 0 and os.path.exists(output_path):
            total_elapsed = time.monotonic() - start
            success_detail = (
                f"✅ 视频导出成功！\n"
                f"{res_msg}\n"
                f"保留片段数: {len(segments)}\n"
                f"成片预计时长: {output_duration:.1f}s\n"
                f"实际视频编码: {used_codec}\n"
                f"运行时间: {total_elapsed:.1f}s\n"
                f"🎯 文件已直接存入 NAS:\n{output_path}"
            )
            if progress:
                progress(1.0, desc="视频导出完成")
            yield output_path, success_detail, make_progress_html(100, "视频导出完成", success_detail)
            return

        last_error = (
            f"FFmpeg returncode={rc}\n"
            f"执行命令:\n{ffmpeg_cmd}\n\n"
            f"STDOUT:\n{out_text}\n\n"
            f"STDERR:\n{err_text}"
        )

    total_elapsed = time.monotonic() - start
    fail_detail = (
        f"❌ FFmpeg 视频渲染失败。\n"
        f"{res_msg}\n"
        f"运行时间: {total_elapsed:.1f}s\n"
        f"最后错误:\n{last_error}"
    )
    if progress:
        progress(1.0, desc="视频导出失败")
    yield None, fail_detail, make_progress_html(100, "视频导出失败", fail_detail)


def run_auto_editor(
    selected_file,
    margin_l,
    margin_r,
    threshold,
    stream,
    width,
    height,
    auto_resolution,
    bg_color,
    export_as,
    v_codec,
    a_codec,
    progress=gr.Progress()
):
    if not selected_file or "❌" in selected_file or "📂" in selected_file:
        yield None, "❌ 请先在下拉菜单中选择一个有效的视频文件！", make_progress_html(0, "未开始", "请选择有效视频文件")
        return

    ae_bin = get_auto_editor_bin()
    if ae_bin is None:
        yield None, (
            "❌ 找不到 auto-editor。\n"
            "请确认文件存在：/opt/auto-editor-web/venv/bin/auto-editor\n"
            "你可以执行：/opt/auto-editor-web/venv/bin/auto-editor --version"
        ), make_progress_html(0, "找不到 auto-editor", "/opt/auto-editor-web/venv/bin/auto-editor")
        return

    input_path = os.path.join(NAS_INPUT_DIR, selected_file)
    base_name = os.path.splitext(selected_file)[0]
    os.makedirs(NAS_OUTPUT_DIR, exist_ok=True)
    os.makedirs(AUTO_EDITOR_TEMP_DIR, exist_ok=True)

    export_width, export_height, res_msg = resolve_export_resolution(
        input_path,
        width,
        height,
        auto_resolution
    )

    if "xml" not in export_as.lower() and "fcpxml" not in export_as.lower():
        output_name = f"{base_name}_ALTERED.mp4"
        output_path = os.path.join(NAS_OUTPUT_DIR, output_name)
        yield from run_media_export_with_ffmpeg(
            ae_bin=ae_bin,
            input_path=input_path,
            output_path=output_path,
            selected_file=selected_file,
            margin_l=margin_l,
            margin_r=margin_r,
            threshold=threshold,
            stream=stream,
            width=export_width,
            height=export_height,
            auto_resolution=auto_resolution,
            bg_color=bg_color,
            video_codec=v_codec,
            audio_codec=a_codec,
            res_msg=res_msg,
            progress=progress
        )
        return

    cmd = [ae_bin, input_path]
    cmd.extend(["--edit", f"audio:threshold={threshold}dB,stream={stream}"])
    cmd.extend(["--margin", f"{margin_l}s,{margin_r}s"])
    cmd.extend(["--resolution", f"{int(export_width)},{int(export_height)}"])
    cmd.extend(["--background", bg_color])

    ext = ".xml" if "Premiere" in export_as or "VEGAS" in export_as else ".fcpxml"
    output_name = f"{base_name}_ALTERED{ext}"

    if "Premiere" in export_as:
        cmd.extend(["--export", "premiere"])
    elif "DaVinci" in export_as:
        cmd.extend(["--export", "resolve"])
    elif "Final Cut" in export_as:
        cmd.extend(["--export", "final-cut-pro"])

    output_path = os.path.join(NAS_OUTPUT_DIR, output_name)
    cmd.extend(["-o", output_path])

    try:
        yield from run_process_with_progress(
            cmd=cmd,
            output_path=output_path,
            res_msg=res_msg,
            selected_file=selected_file,
            export_as=export_as,
            input_path=input_path,
            progress=progress
        )
    except Exception as e:
        yield None, (
            f"❌ 发生未知错误: {str(e)}\n\n"
            f"执行命令:\n{' '.join(cmd)}"
        ), make_progress_html(100, "发生未知错误", str(e))
