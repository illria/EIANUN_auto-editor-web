"""主流程：VAD→智能剪辑→XML/SRT/MP4 导出（run_ai_analysis）与独立字幕生成。"""
from __future__ import annotations

import os
import subprocess
import time
import uuid
import zipfile

import numpy as np
import soundfile as sf
import torch
import gradio as gr
from .timeline import (
    MERGE_GAP_SEC,
    format_srt_time,
    frame_align_and_merge_segments,
    map_asr_segment_to_cut_ranges,
    resolve_xml_rate,
)
from .xml_export import (
    build_ai_export_xml,
)


from .asr import (
    MODAL_ASR_MODE_FORCE,
    transcribe_auto,
    transcribe_final_mp4_for_srt,
)
from .config import (
    FFMPEG_BIN,
    LOCAL_ASR_DEFAULT_MODEL,
    LOCAL_TMP_DIR,
    MAC_NAS_ROOT,
    NAS_INPUT_DIR,
    NAS_OUTPUT_DIR,
    SRT_DIR,
    get_ai_export_dir,
    get_ai_export_path,
    log,
)
from .llm import (
    apply_llm_smart_clip,
    polish_srt_segments_with_llm,
)
from .media import (
    get_video_duration,
    get_video_metadata,
    resolve_export_resolution,
)
from .render import (
    ffmpeg_render_once,
    get_default_video_codec,
)
from .srt import (
    get_srt_video_list,
    normalize_srt_segments_for_display,
    read_srt_to_segments,
    write_srt_from_segments,
    write_srt_segments_raw,
)
from .util import (
    AnalysisResult,
)


AI_READY = False


AI_ERROR = ""


def regenerate_srt_from_existing_export(
    selected_file,
    api_url,
    api_key,
    api_model,
    asr_mode,
    local_model_name,
    local_language,
    polish_srt_enabled=False,
    llm_url="",
    llm_key="",
    llm_model="",
    llm_provider="自动识别",
    polish_existing_only=False,
    srt_polish_level="轻度",
    llm_srt_batch_size=6,
    progress=None
):
    """
    复用上一次导出的文件，只重新生成/润色 SRT。
    - 默认读取 /output/*_AI_EXPORT.mp4 重新 ASR，覆盖 *_AI_EXPORT.srt。
    - 如果 polish_existing_only=True，则只读取已有 SRT 做文本润色，不重新识别音频。
    """
    if not selected_file or "❌" in selected_file or "📂" in selected_file:
        return AnalysisResult("❌ 请先选择一个有效视频文件。", None, ok=False)

    base_name = os.path.splitext(selected_file)[0]
    mp4_path = get_ai_export_path(base_name, "mp4", prefer_existing=True)
    srt_path = get_ai_export_path(base_name, "srt", prefer_existing=True)

    if progress:
        progress(5, desc="检查已导出的文件")

    if polish_existing_only:
        if not os.path.exists(srt_path):
            return AnalysisResult((
                "❌ 找不到已有 SRT，无法只润色。\n"
                f"预期路径: {srt_path}\n"
                "请先生成 SRT，或关闭【只润色已有 SRT】后从已导出的 MP4 重新识别。"
            ), None, ok=False)
        segments = read_srt_to_segments(srt_path)
        if not segments:
            return AnalysisResult(f"❌ 已有 SRT 解析失败或内容为空: {srt_path}", None, ok=False)
        status_msg = (
            "♻️ 已进入只润色已有 SRT 模式。\n"
            f"读取已有字幕: {srt_path}\n"
            f"字幕条数: {len(segments)}"
        )
        if not polish_srt_enabled:
            return AnalysisResult(status_msg + "\n\nℹ️ 未勾选字幕润色，没有需要执行的操作。", srt_path, ok=True)
        if progress:
            progress(45, desc="正在用对话大模型润色已有 SRT")
        polished, polish_log = polish_srt_segments_with_llm(segments, llm_url, llm_key, llm_model, llm_provider, srt_polish_level, llm_srt_batch_size)
        write_srt_segments_raw(polished, srt_path)
        if progress:
            progress(100, desc="已有 SRT 润色完成")
        return AnalysisResult((
            f"✅ 已完成已有 SRT 润色并覆盖保存。\n"
            f"🎯 SRT 路径: {srt_path}\n\n"
            f"{polish_log}"
        ), srt_path, ok=True)

    if not os.path.exists(mp4_path):
        return AnalysisResult((
            "❌ 找不到上次导出的 MP4，无法复用生成 SRT。\n"
            f"预期路径: {mp4_path}\n\n"
            "请先勾选【生成对应 MP4】跑一次 AI 导出；之后就可以用这个按钮单独重生成字幕。"
        ), None, ok=False)

    if progress:
        progress(20, desc="从已导出 MP4 重新识别字幕")

    segments, fallback_text, asr_log = transcribe_final_mp4_for_srt(
        input_path=mp4_path,
        api_url=api_url,
        api_key=api_key,
        api_model=api_model,
        asr_mode=asr_mode,
        local_model_name=local_model_name,
        local_language=local_language
    )

    status_msg = (
        "♻️ 已复用上次导出的 MP4，只重新生成 SRT。\n"
        f"读取 MP4: {mp4_path}\n"
        f"输出 SRT: {srt_path}\n\n"
        f"{asr_log}"
    )

    if segments:
        if polish_srt_enabled:
            if progress:
                progress(80, desc="正在润色新识别的 SRT 文本")
            segments = normalize_srt_segments_for_display(segments)
            segments, polish_log = polish_srt_segments_with_llm(segments, llm_url, llm_key, llm_model, llm_provider, srt_polish_level, llm_srt_batch_size)
            status_msg += f"\n\n{polish_log}"
            write_srt_segments_raw(segments, srt_path)
        else:
            write_srt_from_segments(segments, srt_path)
        if progress:
            progress(100, desc="SRT 重新生成完成")
        return AnalysisResult((
            f"✅ SRT 已重新生成成功！\n"
            f"🎯 文件已覆盖保存至: {srt_path}\n\n"
            f"{status_msg}"
        ), srt_path, ok=True)

    if fallback_text:
        txt_path = get_ai_export_path(base_name, "txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(fallback_text)
        return AnalysisResult((
            f"⚠️ ASR 返回了纯文本但没有时间轴，已保存 TXT。\n"
            f"路径: {txt_path}\n\n"
            f"{status_msg}"
        ), txt_path, ok=True)

    return AnalysisResult((
        "❌ 重新生成 SRT 失败，没有拿到有效字幕内容。\n\n"
        f"{status_msg}"
    ), None, ok=False)


def generate_standalone_srt(
    selected_file,
    standalone_api_url,
    standalone_api_key,
    standalone_api_model,
    standalone_asr_mode,
    standalone_local_model_name,
    standalone_local_language,
    standalone_polish_srt=False,
    standalone_llm_url="",
    standalone_llm_key="",
    standalone_llm_model="",
    standalone_llm_provider="自动识别",
    standalone_polish_level="轻度",
    standalone_llm_batch_size=6
):
    """
    独立字幕生成最终策略：
    - 纯 ASR；
    - 不使用 VAD；
    - 不做 AI 剪辑；
    - 不做固定 8/12 秒切块；
    - 优先使用 word-level timestamps。
    """
    log("========== generate_standalone_srt called ==========")
    log(f"selected_file={selected_file}")

    if not selected_file or "❌" in selected_file or "📂" in selected_file:
        return "请先选择文件", None

    base_name = os.path.splitext(selected_file)[0]
    input_path = os.path.join(SRT_DIR, selected_file)
    out_path = os.path.join(SRT_DIR, f"{base_name}.srt")

    try:
        segments, fallback_text, asr_log = transcribe_auto(
            input_path=input_path,
            api_url=standalone_api_url,
            api_key=standalone_api_key,
            api_model=standalone_api_model,
            asr_mode=standalone_asr_mode,
            local_model_name=standalone_local_model_name,
            local_language=standalone_local_language
        )

        if segments:
            status_parts = [
                "✅ 独立字幕识别成功！",
                "🎯 字幕时间轴基准: 当前所选视频/音频文件",
                "✂️ 识别方式: 纯 ASR，不使用 VAD，不进行 AI 剪辑/重映射。",
                "🧭 时间轴策略: 优先使用 ASR word 时间戳；接口不支持 words 时回退 segment 时间轴。",
                asr_log
            ]

            # API 返回 word_ts 时已经是短字幕，normalize 不会重新分配时间。
            # 如果没有 word_ts，normalize 只做显示友好处理。
            segments = normalize_srt_segments_for_display(segments)

            if standalone_polish_srt:
                if standalone_llm_key and standalone_llm_model and standalone_llm_url:
                    segments, polish_log = polish_srt_segments_with_llm(
                        segments,
                        standalone_llm_url,
                        standalone_llm_key,
                        standalone_llm_model,
                        standalone_llm_provider,
                        standalone_polish_level,
                        standalone_llm_batch_size
                    )
                    status_parts.append(polish_log)
                else:
                    status_parts.append("⚠️ 已勾选字幕优化，但没有填写对话大模型 URL / Key / 模型名，已跳过优化。")

            write_srt_segments_raw(segments, out_path)
            status_parts.append(f"🎯 文件已原地保存至: {out_path}")
            return "\n\n".join(status_parts), out_path

        if fallback_text:
            txt_path = os.path.join(SRT_DIR, f"{base_name}.txt")
            with open(txt_path, "w", encoding="utf-8") as tf_out:
                tf_out.write(fallback_text)
            return (
                f"⚠️ 没有返回时间轴，已保存为纯文本。\n"
                f"{asr_log}\n\n"
                f"🎯 路径: {txt_path}"
            ), txt_path

        return (
            f"❌ 字幕生成失败，没有拿到有效文本。\n"
            f"{asr_log}"
        ), None

    except Exception as e:
        return f"❌ 独立字幕处理失败: {str(e)}", None


def run_ai_analysis(
    selected_file,
    margin_l,
    margin_r,
    vad_threshold,
    is_export=False,
    width=1920,
    height=1080,
    auto_resolution=True,
    gen_srt=False,
    api_url="",
    api_key="",
    api_model="",
    asr_mode="自动：小视频 API / 大视频本地",
    local_model_name=LOCAL_ASR_DEFAULT_MODEL,
    local_language="auto",
    bg_color="#000000",
    video_codec=None,
    audio_codec="aac",
    export_mp4=True,
    export_xml=True,
    export_zip=True,
    smart_clip_enabled=False,
    smart_clip_mode="标准",
    polish_srt_enabled=False,
    llm_url="",
    llm_key="",
    llm_model="",
    llm_provider="自动识别",
    srt_polish_level="轻度",
    llm_clip_batch_size=8,
    llm_srt_batch_size=6,
    progress=gr.Progress()
):
    log("========== run_ai_analysis called ==========")
    log(f"selected_file={selected_file}, is_export={is_export}, gen_srt={gen_srt}")

    # 结构化结果标记：后台任务据此判断每一项是否真的产出（不再匹配中文提示语）
    _xml_ok = False
    _mp4_ok = False
    _srt_ok = False

    if progress:
        progress(0.02, desc="AI 任务初始化")

    if not selected_file or "❌" in selected_file or "📂" in selected_file:
        return AnalysisResult("请选择文件", None, ok=False)

    if not AI_READY:
        return AnalysisResult(f"❌ AI 引擎未成功加载，无法运行 AI 剪辑。\n错误: {AI_ERROR}", None, ok=False)

    if is_export and (not export_xml) and (not gen_srt) and (not export_mp4):
        return AnalysisResult("❌ 请至少勾选一个导出内容：XML / SRT / MP4。", None, ok=False)

    input_path = os.path.join(NAS_INPUT_DIR, selected_file)
    # 每次调用唯一的临时文件名：AI 预览和后台导出可能同时在跑，以前同 pid 共用
    # ai_vad_<pid>.wav，会互相覆盖/删除。
    tmp_wav = os.path.join(
        LOCAL_TMP_DIR,
        f"ai_vad_{os.getpid()}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.wav"
    )

    try:
        audio_cmd = [
            FFMPEG_BIN,
            "-i", input_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            tmp_wav,
            "-y"
        ]

        log("开始提取 AI VAD 音频")
        if progress:
            progress(0.10, desc="提取音频用于 AI VAD")

        audio_result = subprocess.run(
            audio_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if audio_result.returncode != 0 or not os.path.exists(tmp_wav):
            return AnalysisResult((
                "❌ AI 音频提取失败。\n\n"
                f"执行命令:\n{' '.join(audio_cmd)}\n\n"
                f"STDERR:\n{audio_result.stderr}"
            ), None, ok=False)

        log("AI VAD 音频提取完成，开始读取音频")
        if progress:
            progress(0.22, desc="读取音频")

        audio_data, _ = sf.read(tmp_wav)
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)

        wav = torch.from_numpy(audio_data).float().unsqueeze(0)

        log("开始 Silero VAD 分析")
        if progress:
            progress(0.35, desc="AI 正在分析语音片段")

        speech_timestamps = get_speech_timestamps(
            wav,
            vad_model,
            sampling_rate=16000,
            threshold=vad_threshold,
            min_speech_duration_ms=250,
            min_silence_duration_ms=350,
            speech_pad_ms=0
        )

        log(f"Silero VAD 完成，检测到片段数: {len(speech_timestamps)}")
        if progress:
            progress(0.55, desc="AI 分析完成，读取视频信息")

        meta = get_video_metadata(input_path)
        fps_val = meta["fps_val"] if meta["ok"] else 30.0
        # 按源素材实际帧率生成 XML（24 / 25 / 29.97 / 50 / 59.94 等），不再只分 30/60 两档。
        xml_timebase, xml_ntsc, fps = resolve_xml_rate(fps_val)
        log(f"XML 帧率: timebase={xml_timebase} ntsc={xml_ntsc} fps={fps:.3f} (ffprobe={fps_val})")

        duration = get_video_duration(input_path)
        total_frames = int(round(duration * fps))

        export_width, export_height, res_msg = resolve_export_resolution(
            input_path,
            width,
            height,
            auto_resolution
        )

        segments = []
        for seg in speech_timestamps:
            s = max(0, (seg["start"] / 16000.0) - margin_l)
            e = min(duration, (seg["end"] / 16000.0) + margin_r)

            if not segments or s > segments[-1][1]:
                segments.append([s, e])
            else:
                segments[-1][1] = max(segments[-1][1], e)

        if not segments:
            return AnalysisResult("⚠️ AI 没有检测到可保留语音片段，请降低 AI 严格度或者检查音频。", None, ok=False)

        smart_clip_log = ""
        if is_export and smart_clip_enabled:
            try:
                if progress:
                    progress(0.60, desc="智能剪辑：识别候选片段文字")
                log("开始智能剪辑：先对原视频做 ASR，供对话大模型判断片段价值")
                clip_asr_segments, _clip_fallback, clip_asr_log = transcribe_auto(
                    input_path=input_path,
                    api_url=api_url,
                    api_key=api_key,
                    api_model=api_model,
                    asr_mode=asr_mode,
                    local_model_name=local_model_name,
                    local_language=local_language
                )
                smart_clip_log += f"\n\n{clip_asr_log}"
                if progress:
                    progress(0.66, desc="智能剪辑：对话大模型判断保留片段")
                segments, clip_log = apply_llm_smart_clip(
                    segments=segments,
                    asr_segments=clip_asr_segments,
                    audio_data=audio_data,
                    sample_rate=16000,
                    llm_url=llm_url,
                    llm_key=llm_key,
                    llm_model=llm_model,
                    llm_provider=llm_provider,
                    smart_mode=smart_clip_mode,
                    llm_batch_size=llm_clip_batch_size
                )
                smart_clip_log += f"\n\n{clip_log}"
                if not segments:
                    return AnalysisResult("⚠️ 智能剪辑后没有可保留片段，请降低严格度或关闭智能剪辑。", None, ok=False)
            except Exception as e:
                smart_clip_log += f"\n\n⚠️ 智能剪辑异常，已继续使用 VAD 片段: {str(e)}"

        if not is_export:
            html = (
                '<div style="position: relative; width: 100%; height: 50px; '
                'background-color: #222; border-radius: 6px; overflow: hidden; '
                'border: 1px solid #444;">'
            )

            kept = 0
            for s, e in segments:
                kept += (e - s)
                html += (
                    f'<div style="position: absolute; left: {(s / duration) * 100}%; '
                    f'width: {((e - s) / duration) * 100}%; height: 100%; '
                    f'background-color: #a855f7;"></div>'
                )

            cut_time = duration - kept
            save_pct = (cut_time / duration) * 100 if duration > 0 else 0

            html += (
                "</div>"
                f"<p style='color:#a855f7; font-size:14px; margin-top:8px;'>"
                f"⏱️ 原片: <b>{duration:.1f}s</b> | "
                f"✂️ AI 预计剪掉: <b>{cut_time:.1f}s</b> "
                f"(省去 {save_pct:.1f}% 的废片)<br>{res_msg}</p>"
            )

            return AnalysisResult(html, None, ok=True, preview=True)

        os.makedirs(NAS_OUTPUT_DIR, exist_ok=True)
        ai_output_dir = get_ai_export_dir(selected_file)

        out_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT.xml"
        out_path = os.path.join(ai_output_dir, out_name)

        export_segments = frame_align_and_merge_segments(segments, fps, MERGE_GAP_SEC)
        xml = build_ai_export_xml(
            selected_file, input_path, export_width, export_height,
            fps, xml_timebase, xml_ntsc, total_frames, export_segments
        )


        if progress:
            progress(0.75, desc="写入 AI 输出文件")

        segments_for_output = export_segments if export_segments else segments
        generated_paths = []

        if export_xml:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(xml)
            generated_paths.append(out_path)
            _xml_ok = True
            status_msg = (
                f"✅ AI XML 生成成功！\n"
                f"🎯 XML 已存入 NAS:\n{out_path}\n"
                f"{res_msg}\n"
                f"🎯 Mac 路径已映射为: {MAC_NAS_ROOT}/input"
            )
        else:
            status_msg = (
                f"✅ AI 剪辑片段分析完成。\n"
                f"ℹ️ 本次未勾选 XML，所以不会写入 XML 文件。\n"
                f"{res_msg}\n"
                f"🎯 Mac 路径仍按 {MAC_NAS_ROOT}/input 映射。"
            )

        if smart_clip_log:
            status_msg += smart_clip_log

        # 字幕工作流优化：
        # - 如果同时勾选 MP4 和 SRT，先渲染最终 MP4，再从最终 MP4 的音频重新识别 SRT。
        #   这样 SRT 与最终成片声音天然同步，也不会多识别一次原片，通常还更快（成片更短）。
        # - 如果只勾选 SRT、不勾选 MP4，才走原视频 ASR + AI 片段时间轴映射。
        defer_srt_until_after_mp4 = bool(gen_srt and export_mp4)

        if gen_srt and defer_srt_until_after_mp4:
            status_msg += (
                "\n\n📝 已勾选 SRT + MP4：字幕将等 MP4 成片生成后，"
                "直接从最终 MP4 音频重新识别。这样比从原片映射字幕更稳，"
                "并且通常不会增加总耗时，因为不再提前识别原片音频。"
            )

        if gen_srt and not defer_srt_until_after_mp4:
            try:
                log("开始字幕识别 ASR（未勾选 MP4，使用原片 ASR + AI 时间轴映射）")
                if progress:
                    progress(0.82, desc="开始字幕识别 ASR")

                asr_segments, fallback_text, asr_log = transcribe_auto(
                    input_path=input_path,
                    api_url=api_url,
                    api_key=api_key,
                    api_model=api_model,
                    asr_mode=asr_mode,
                    local_model_name=local_model_name,
                    local_language=local_language
                )

                status_msg += f"\n\n{asr_log}"

                if asr_segments:
                    srt_txt = ""
                    srt_index = 1

                    for s_data in asr_segments:
                        orig_start = s_data["start"]
                        orig_end = s_data["end"]
                        text = s_data.get("text", "").strip()
                        if not text:
                            continue

                        mapped_ranges = map_asr_segment_to_cut_ranges(orig_start, orig_end, segments_for_output)
                        if not mapped_ranges:
                            continue

                        new_start = mapped_ranges[0][0]
                        new_end = mapped_ranges[-1][1]

                        if new_end - new_start > 0.05:
                            srt_txt += (
                                f"{srt_index}\n"
                                f"{format_srt_time(new_start)} --> {format_srt_time(new_end)}\n"
                                f"{text}\n\n"
                            )
                            srt_index += 1

                    srt_out_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT.srt"
                    srt_out_path = os.path.join(ai_output_dir, srt_out_name)

                    with open(srt_out_path, "w", encoding="utf-8") as sf_out:
                        sf_out.write(srt_txt)
                    generated_paths.append(srt_out_path)
                    _srt_ok = True

                    status_msg += f"\n\n📝 完美对齐的 SRT 字幕已生成: {srt_out_name}"

                elif fallback_text:
                    txt_out_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT.txt"
                    txt_out_path = os.path.join(ai_output_dir, txt_out_name)

                    with open(txt_out_path, "w", encoding="utf-8") as tf_out:
                        tf_out.write(fallback_text)
                    generated_paths.append(txt_out_path)
                    _srt_ok = True

                    status_msg += f"\n\n⚠️ 识别成功但没有时间轴，已保存纯文本: {txt_out_name}"

                else:
                    status_msg += "\n\n⚠️ 语音识别没有返回有效字幕内容"

            except Exception as e:
                status_msg += f"\n\n⚠️ 字幕生成异常: {str(e)}"

        # 用同一份 AI VAD segments 直接渲染对应 MP4，保证 MP4 / XML / SRT 三者完全同源。
        if export_mp4:
            mp4_out_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT.mp4"
            mp4_out_path = os.path.join(ai_output_dir, mp4_out_name)
            selected_video_codec = video_codec or get_default_video_codec()
            selected_audio_codec = audio_codec or "aac"
            codecs_to_try = [selected_video_codec]
            if selected_video_codec in ["h264_qsv", "hevc_qsv", "h264_vaapi", "hevc_vaapi"]:
                codecs_to_try.append("libx264")

            status_msg += (
                "\n\n🎬 开始导出与 AI XML/SRT 完全对应的 MP4。"
                f"\n视频编码: {selected_video_codec}"
                f"\nMP4 输出: {mp4_out_path}"
            )
            log("开始渲染 AI 对应 MP4: " + mp4_out_path)

            last_error = ""
            used_codec = selected_video_codec
            render_ok = False
            for attempt_idx, codec in enumerate(codecs_to_try):
                if attempt_idx > 0:
                    status_msg += (
                        f"\n\n⚠️ {selected_video_codec} 渲染失败，自动回退到 libx264 CPU 编码。"
                        f"\n失败原因:\n{last_error[-2500:]}"
                    )

                base_pct = 0.88 if gen_srt else 0.78
                if progress:
                    progress(base_pct, desc=f"开始渲染 AI 对应 MP4 ({codec})")

                rc, out_text, err_text, elapsed_render, ffmpeg_cmd = ffmpeg_render_once(
                    input_path=input_path,
                    output_path=mp4_out_path,
                    segments=segments_for_output,
                    width=export_width,
                    height=export_height,
                    bg_color=bg_color,
                    video_codec=codec,
                    audio_codec=selected_audio_codec,
                    progress=progress,
                    progress_base=78,
                    progress_span=15 if gen_srt else 20
                )
                used_codec = codec

                if rc == 0 and os.path.exists(mp4_out_path):
                    generated_paths.append(mp4_out_path)
                    _mp4_ok = True
                    status_msg += (
                        f"\n\n✅ AI 对应 MP4 已生成: {mp4_out_name}"
                        f"\n实际视频编码: {used_codec}"
                        f"\n渲染耗时: {elapsed_render:.1f}s"
                    )


                    # 如果同时勾选了 SRT 和 MP4，SRT 必须以最终 MP4 为准重新识别，
                    # 这样字幕与成片音频同步，避免原片时间轴映射在 VFR/关键帧/编码延迟下漂移。
                    if gen_srt:
                        try:
                            log("开始从最终 MP4 重新识别 SRT，确保字幕与成片声音同步")
                            if progress:
                                progress(0.94, desc="从最终 MP4 音频重新识别 SRT")

                            final_asr_segments, final_fallback_text, final_asr_log = transcribe_final_mp4_for_srt(
                                input_path=mp4_out_path,
                                api_url=api_url,
                                api_key=api_key,
                                api_model=api_model,
                                asr_mode=asr_mode,
                                local_model_name=local_model_name,
                                local_language=local_language
                            )
                            status_msg += f"\n\n{final_asr_log}"

                            srt_out_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT.srt"
                            srt_out_path = os.path.join(ai_output_dir, srt_out_name)

                            if final_asr_segments:
                                if polish_srt_enabled:
                                    final_asr_segments = normalize_srt_segments_for_display(final_asr_segments)
                                    final_asr_segments, polish_log = polish_srt_segments_with_llm(
                                        final_asr_segments, llm_url, llm_key, llm_model, llm_provider, srt_polish_level, llm_srt_batch_size
                                    )
                                    status_msg += f"\n\n{polish_log}"
                                    write_srt_segments_raw(final_asr_segments, srt_out_path)
                                else:
                                    write_srt_from_segments(final_asr_segments, srt_out_path)
                                generated_paths.append(srt_out_path)
                                _srt_ok = True
                                status_msg += (
                                    f"\n\n📝 完美对齐的 SRT 字幕已生成: {srt_out_name}"
                                    "\n字幕来源: 最终 MP4 音频重新识别，优先保证与导出视频声音同步。"
                                )
                            elif final_fallback_text:
                                txt_out_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT.txt"
                                txt_out_path = os.path.join(ai_output_dir, txt_out_name)
                                with open(txt_out_path, "w", encoding="utf-8") as tf_out:
                                    tf_out.write(final_fallback_text)
                                generated_paths.append(txt_out_path)
                                _srt_ok = True
                                status_msg += f"\n\n⚠️ 最终 MP4 识别成功但没有时间轴，已保存纯文本: {txt_out_name}"
                            else:
                                status_msg += "\n\n⚠️ 最终 MP4 语音识别没有返回有效字幕内容"
                        except Exception as e:
                            status_msg += f"\n\n⚠️ 最终 MP4 字幕生成异常: {str(e)}"
                    render_ok = True
                    break

                last_error = (
                    f"FFmpeg returncode={rc}\n"
                    f"执行命令:\n{ffmpeg_cmd}\n\n"
                    f"STDOUT:\n{out_text}\n\n"
                    f"STDERR:\n{err_text}"
                )

            if not render_ok:
                status_msg += (
                    "\n\n❌ AI XML/SRT 已生成，但对应 MP4 渲染失败。"
                    f"\n最后错误:\n{last_error}"
                )

        bundle_path = None
        if export_zip and generated_paths:
            try:
                bundle_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT_BUNDLE.zip"
                bundle_path = os.path.join(ai_output_dir, bundle_name)
                with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_STORED) as zf:
                    for fp in generated_paths:
                        if fp and os.path.exists(fp):
                            zf.write(fp, arcname=os.path.basename(fp))
                status_msg += f"\n\n📦 已按勾选项打包下载文件: {bundle_path}"
            except Exception as e:
                status_msg += f"\n\n⚠️ 打包 ZIP 失败: {str(e)}"
        elif export_zip and not generated_paths:
            status_msg += "\n\n⚠️ 已勾选 ZIP，但没有可打包的输出文件。"
        else:
            status_msg += "\n\nℹ️ 本次未勾选 ZIP 打包。"

        if progress:
            progress(1.0, desc="AI 勾选项导出完成")

        return AnalysisResult(
            status_msg,
            bundle_path or (generated_paths[-1] if generated_paths else None),
            ok=True,
            xml_ok=_xml_ok,
            mp4_ok=_mp4_ok,
            srt_ok=_srt_ok,
        )

    except Exception as e:
        return AnalysisResult(f"❌ AI 导出失败: {str(e)}", None, ok=False)

    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def generate_standalone_srt_batch_modal(
    standalone_api_url,
    standalone_api_key,
    standalone_api_model,
    standalone_local_model_name,
    standalone_local_language,
    overwrite_existing=False,
    standalone_polish_srt=False,
    standalone_llm_url="",
    standalone_llm_key="",
    standalone_llm_model="",
    standalone_llm_provider="自动识别",
    standalone_polish_level="轻度",
    standalone_llm_batch_size=6
):
    """批量处理 /mnt/nas_videos/input/srt 下所有视频/音频，强制走 Modal GPU ASR。"""
    files = [x for x in get_srt_video_list() if x and "❌" not in x and "📂" not in x]
    if not files:
        return "❌ srt 目录没有可处理的视频/音频文件。", None

    logs = [
        "🚀 Modal GPU 批量独立字幕开始",
        f"目录: {SRT_DIR}",
        f"文件数: {len(files)}",
        f"覆盖已有 SRT: {'是' if overwrite_existing else '否'}",
        f"Whisper 模型: {standalone_local_model_name} / 语言: {standalone_local_language}",
        ""
    ]
    generated = []
    skipped = 0
    failed = 0

    for idx, filename in enumerate(files, 1):
        base_name = os.path.splitext(filename)[0]
        out_path = os.path.join(SRT_DIR, f"{base_name}.srt")
        logs.append(f"[{idx}/{len(files)}] {filename}")
        if os.path.exists(out_path) and not overwrite_existing:
            skipped += 1
            generated.append(out_path)
            logs.append(f"  ⏭️ 已存在，跳过: {out_path}")
            continue

        status, path = generate_standalone_srt(
            selected_file=filename,
            standalone_api_url=standalone_api_url,
            standalone_api_key=standalone_api_key,
            standalone_api_model=standalone_api_model,
            standalone_asr_mode=MODAL_ASR_MODE_FORCE,
            standalone_local_model_name=standalone_local_model_name,
            standalone_local_language=standalone_local_language,
            standalone_polish_srt=standalone_polish_srt,
            standalone_llm_url=standalone_llm_url,
            standalone_llm_key=standalone_llm_key,
            standalone_llm_model=standalone_llm_model,
            standalone_llm_provider=standalone_llm_provider,
            standalone_polish_level=standalone_polish_level,
            standalone_llm_batch_size=standalone_llm_batch_size
        )
        if path and os.path.exists(path):
            generated.append(path)
            logs.append(f"  ✅ 完成: {path}")
        else:
            failed += 1
            logs.append("  ❌ 失败")
        logs.append("  " + str(status).replace("\n", "\n  ")[:1800])
        logs.append("")

    logs.append(f"✅ 批量完成：生成/可下载 {len(generated)} 个，跳过 {skipped} 个，失败 {failed} 个。")
    return "\n".join(logs), generated if generated else None


# ---- AI 引擎初始化（Silero VAD） ----
try:
    log("🚀 正在加载 AI 语音识别引擎 (Silero VAD)...")
    vad_model, vad_utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False
    )
    (get_speech_timestamps, _, _, _, _) = vad_utils
    AI_READY = True
    log("✅ Silero VAD 加载完成")
except Exception as e:
    AI_ERROR = str(e)
    log(f"⚠️ AI 引擎加载失败: {e}")
