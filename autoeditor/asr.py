"""语音识别：API（OpenAI 兼容）/ 本地 faster-whisper / Modal GPU，及字幕段质量校验。"""
from __future__ import annotations

import os
import subprocess
import time

import numpy as np
import requests


from .config import (
    ASR_AUTO_API_MAX_DURATION_SEC,
    ASR_AUTO_API_MAX_FILE_MB,
    FFMPEG_BIN,
    LOCAL_ASR_COMPUTE_TYPE,
    LOCAL_ASR_CPU_THREADS,
    LOCAL_ASR_DEFAULT_MODEL,
    LOCAL_ASR_DEVICE,
    LOCAL_ASR_NUM_WORKERS,
    LOCAL_TMP_DIR,
    log,
)
from .media import (
    get_video_duration,
)
from .util import (
    _clean_subtitle_text,
    _join_caption_text,
    _strip_for_subtitle_compare,
)


_LOCAL_ASR_MODEL_CACHE = {}


def extract_audio_for_asr(input_path, output_audio_path):
    """
    统一抽取 16kHz 单声道 FLAC。
    FLAC 比 WAV 小很多，更适合免费 API，也适合本地 faster-whisper。
    """
    cmd = [
        FFMPEG_BIN,
        "-i", input_path,
        "-vn",
        "-map", "0:a:0?",
        "-af", "highpass=f=80,lowpass=f=8000,loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "flac",
        output_audio_path,
        "-y"
    ]

    log("ASR 音频抽取命令: " + " ".join(cmd))

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0 or not os.path.exists(output_audio_path):
        return False, (
            "❌ ASR 音频抽取失败。\n\n"
            f"执行命令:\n{' '.join(cmd)}\n\n"
            f"STDERR:\n{result.stderr}"
        )

    return True, "✅ ASR 音频抽取成功"


def normalize_asr_segments(raw_segments):
    clean = []

    if not raw_segments:
        return []

    for s in raw_segments:
        try:
            if isinstance(s, dict):
                start = s.get("start")
                end = s.get("end")
                text = s.get("text", "")
            else:
                start = getattr(s, "start", None)
                end = getattr(s, "end", None)
                text = getattr(s, "text", "")

            clean.append({
                "start": float(start),
                "end": float(end),
                "text": str(text).strip()
            })
        except Exception:
            continue

    return [s for s in clean if s["end"] > s["start"] and s["text"]]


def get_local_asr_model(model_name):
    """
    加载并缓存 faster-whisper 本地模型。
    第一次运行会自动下载模型，后面复用内存缓存。
    """
    cache_key = f"{model_name}-{LOCAL_ASR_DEVICE}-{LOCAL_ASR_COMPUTE_TYPE}-{LOCAL_ASR_CPU_THREADS}"

    if cache_key in _LOCAL_ASR_MODEL_CACHE:
        return _LOCAL_ASR_MODEL_CACHE[cache_key]

    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        raise RuntimeError(
            "本地识别依赖 faster-whisper 未安装。\n"
            "请执行：/opt/auto-editor-web/venv/bin/python -m pip install -U faster-whisper\n"
            f"原始错误: {e}"
        )

    log(f"开始加载本地 Whisper 模型: {model_name}, cpu_threads={LOCAL_ASR_CPU_THREADS}, compute={LOCAL_ASR_COMPUTE_TYPE}")

    model = WhisperModel(
        model_name,
        device=LOCAL_ASR_DEVICE,
        compute_type=LOCAL_ASR_COMPUTE_TYPE,
        cpu_threads=LOCAL_ASR_CPU_THREADS,
        num_workers=LOCAL_ASR_NUM_WORKERS
    )

    _LOCAL_ASR_MODEL_CACHE[cache_key] = model
    log(f"本地 Whisper 模型加载完成: {model_name}")
    return model


def build_caption_segments_from_words(words, max_chars=18, max_duration=3.2, max_gap=0.55):
    """
    用 ASR 返回的 word-level timestamp 生成短字幕。

    重要保护：
    某些 OpenAI-compatible 中转 / ASR 服务会返回“看起来有 words，但中文 word 时间戳严重异常”的结果，
    例如一个两字词占 10 多秒。这种 words 不能用于 SRT，否则就会出现：
    00:00:57 --> 00:01:15 只有“可以”两个字。
    所以 transcribe_with_api() 会先调用 validate_word_timestamps() 做质量检查；
    只有通过检查的 words 才进入这里。
    """
    out = []
    buf = ""
    start = None
    end = None
    last_word_end = None
    hard_stops = set("。！？!?；;")
    soft_stops = set("，,、")

    def flush():
        nonlocal buf, start, end, last_word_end
        txt = _clean_subtitle_text(buf)
        if txt and start is not None and end is not None and end > start:
            # 再做一道兜底：极短文本不能占用很长时间。
            # 这不是重新对齐，只是防止异常 word 时间戳污染最终 SRT。
            core_len = max(1, len(_strip_for_subtitle_compare(txt)))
            dur = float(end) - float(start)
            if dur > 5.0 and core_len <= 4:
                end = float(start) + min(2.2, max(0.6, core_len * 0.45))
            out.append({"start": float(start), "end": float(end), "text": txt, "_word_ts": True})
        buf = ""
        start = None
        end = None
        last_word_end = None

    for w in words or []:
        wt = _clean_subtitle_text(w.get("word") or w.get("text") or "")
        if not wt:
            continue
        try:
            ws = float(w.get("start"))
            we = float(w.get("end"))
        except Exception:
            continue
        if we <= ws:
            continue

        if buf and last_word_end is not None and ws - last_word_end > max_gap:
            flush()

        candidate = _join_caption_text(buf, wt)
        dur_if_add = we - (start if start is not None else ws)
        too_long = len(candidate) > max_chars
        too_long_time = dur_if_add > max_duration

        if buf and (too_long or too_long_time):
            flush()

        if start is None:
            start = ws
        buf = _join_caption_text(buf, wt)
        end = we
        last_word_end = we

        if wt[-1:] in hard_stops or (wt[-1:] in soft_stops and len(buf) >= max(10, int(max_chars * 0.7))):
            flush()

    flush()

    cleaned = []
    last_end = 0.0
    for item in out:
        s0 = max(float(item["start"]), last_end)
        e0 = max(float(item["end"]), s0 + 0.20)
        txt = _clean_subtitle_text(item.get("text", ""))
        if txt:
            cleaned.append({"start": s0, "end": e0, "text": txt, "_word_ts": True})
            last_end = e0
    return cleaned


def validate_word_timestamps(words, audio_duration=None):
    """
    判断 ASR 返回的 words 是否适合直接生成 SRT。

    需要这个函数是因为某些接口会返回错误的中文 word 时间戳：
    - 单个两三字词跨度 6-20 秒
    - words 数量很少但覆盖很长音频
    - 一条字幕只有“我们 / 可以”却占十几秒

    这些情况必须回退到 segment 时间轴，否则字幕内容会严重缺失。
    """
    valid = []
    for w in words or []:
        txt = _clean_subtitle_text(w.get("word") or w.get("text") or "")
        try:
            s = float(w.get("start"))
            e = float(w.get("end"))
        except Exception:
            continue
        if not txt or e <= s:
            continue
        core_len = max(1, len(_strip_for_subtitle_compare(txt)))
        dur = e - s
        valid.append((txt, s, e, dur, core_len))

    if len(valid) < 3:
        return False, f"words 数量过少: {len(valid)}"

    bad_short_long = 0
    very_long = 0
    total_dur = 0.0
    total_chars = 0

    for txt, s, e, dur, core_len in valid:
        total_dur += dur
        total_chars += core_len
        if dur > 5.0 and core_len <= 4:
            bad_short_long += 1
        if dur > 8.0:
            very_long += 1
        # 单字/短词每个字超过 1.8 秒，基本就是异常 word timestamp。
        if dur / max(1, core_len) > 1.8 and dur > 4.0:
            bad_short_long += 1

    if bad_short_long >= 1:
        examples = [
            f"{txt}:{dur:.1f}s"
            for txt, s, e, dur, core_len in valid
            if (dur > 5.0 and core_len <= 4) or (dur / max(1, core_len) > 1.8 and dur > 4.0)
        ][:3]
        return False, "检测到异常短词长时间戳: " + " / ".join(examples)

    if very_long >= 1:
        return False, f"存在单个 word 超长时长: {very_long} 个"

    # 如果整段 words 的文本密度太低，也说明漏词严重。
    if total_dur > 20 and total_chars / max(total_dur, 1e-6) < 1.2:
        return False, f"words 文本密度过低: {total_chars / max(total_dur, 1e-6):.2f} 字/秒"

    return True, "words 时间戳质量正常"


def validate_caption_segments_for_srt(segments, media_duration=None):
    """
    对由 word timestamps 生成的字幕再做一道质量检查。
    有些 ASR 接口返回的 words 本身看起来合法，但组合后会出现：
    - “我们”占 6 秒
    - “可以”占 17 秒
    这种字幕会让后半段完全乱掉，所以必须回退到 segment 时间轴。
    """
    if not segments:
        return False, "没有生成字幕段"

    bad = []
    total_chars = 0
    total_dur = 0.0
    prev_end = -1.0
    overlap_count = 0

    for seg in segments:
        txt = _clean_subtitle_text(seg.get("text", ""))
        core_len = len(_strip_for_subtitle_compare(txt))
        try:
            start = float(seg.get("start", 0))
            end = float(seg.get("end", 0))
        except Exception:
            bad.append("时间字段异常")
            continue
        dur = end - start
        if start < prev_end - 0.08:
            overlap_count += 1
        prev_end = max(prev_end, end)
        if not txt or dur <= 0:
            bad.append("空字幕/无效时长")
            continue
        total_chars += max(1, core_len)
        total_dur += max(0.0, dur)

        # 极短文本不能占用很久。中文 ASR 的坏 word 时间戳最常见就是这个。
        if core_len <= 2 and dur > 3.0:
            bad.append(f"短字幕超长: {txt}:{dur:.1f}s")
        elif core_len <= 4 and dur > 5.0:
            bad.append(f"短字幕超长: {txt}:{dur:.1f}s")
        elif dur > 8.0 and core_len / max(dur, 1e-6) < 1.6:
            bad.append(f"字幕文本密度过低: {txt[:12]}:{dur:.1f}s")

    if overlap_count > 0:
        bad.append(f"字幕时间重叠 {overlap_count} 处")

    if bad:
        return False, " / ".join(bad[:5])

    if total_dur > 20 and total_chars / max(total_dur, 1e-6) < 1.5:
        return False, f"整体字幕文本密度过低: {total_chars / max(total_dur, 1e-6):.2f} 字/秒"

    return True, "字幕段质量正常"


ASR_PROMPT_ZH = "这是一段中文为主、夹杂英文技术词的视频口播或录屏讲解。请准确转写为简体中文，英文软件名、模型名、命令、路径保持原样，不要翻译，不要添加原音频中没有的内容。"


ASR_PROMPT_DEFAULT = "这是一段视频口播或录屏讲解。请按原语言准确转写，英文软件名、模型名、命令、路径保持原样，不要翻译，不要添加原音频中没有的内容。"


def transcribe_with_api(audio_path, api_url, api_key, api_model, language=None):
    """API 字幕识别。

    language: "auto" / None → 不传 language 字段，由 Whisper 自动检测；
              传 "zh" / "en" / "ja" / "ko" → 按该语言识别。
    以前这里写死 language=zh，非中文素材的 API 字幕会识别错误。
    """
    if not api_key:
        raise RuntimeError("API Key 为空，无法使用 API 识别")

    headers = {"Authorization": f"Bearer {api_key}"}
    lang = str(language or "").strip().lower()
    if lang in ("auto", "none"):
        lang = ""
    base_data = {
        "model": api_model,
        "response_format": "verbose_json",
        "temperature": 0,
    }
    if lang:
        base_data["language"] = lang
    base_data["prompt"] = ASR_PROMPT_ZH if lang in ("", "zh", "zh-cn", "zh-hans") else ASR_PROMPT_DEFAULT

    def post_once(data):
        with open(audio_path, "rb") as wf:
            files = {"file": (os.path.basename(audio_path), wf, "audio/flac")}
            return requests.post(api_url, headers=headers, data=data, files=files, timeout=180)

    # 优先请求 word-level timestamp。OpenAI-compatible 中转/不同模型不一定支持，失败则自动回退。
    data_with_words = dict(base_data)
    data_with_words["timestamp_granularities[]"] = "word"
    res = post_once(data_with_words)

    used_word_request = True
    if res.status_code != 200:
        err = (res.text or "")[:500]
        # 很多中转站/模型不支持 timestamp_granularities，不能因此让字幕失败。
        if res.status_code in (400, 404, 422) or "timestamp" in err.lower() or "granular" in err.lower():
            used_word_request = False
            res = post_once(base_data)

    if res.status_code != 200:
        raise RuntimeError(f"API 请求失败 HTTP {res.status_code}: {res.text}")

    res_json = res.json()
    words = res_json.get("words") or []
    fallback_text = res_json.get("text", "") or ""
    api_segments = res_json.get("segments") or []

    # 注意：有些 OpenAI-compatible 中转站会返回 words，但中文 word 时间戳质量很差。
    # 所以不能只检查原始 words，还要检查最终生成的字幕段。
    if words:
        words_ok, words_reason = validate_word_timestamps(words)
        if words_ok:
            word_segments = build_caption_segments_from_words(words)
            caption_ok, caption_reason = validate_caption_segments_for_srt(word_segments)
            if caption_ok:
                return word_segments, fallback_text, "🌐 已使用 API 语音识别（word 时间戳短字幕模式）"
            words_ok = False
            words_reason = f"word 生成字幕异常：{caption_reason}"

        # 有些接口会返回错误的中文 word 时间戳。必须回退，否则会出现“一两个字占十几秒”的字幕。
        segments = normalize_asr_segments(api_segments)
        if segments:
            return segments, fallback_text, f"🌐 已使用 API 语音识别（words 时间戳异常，已回退 segment 时间轴：{words_reason}）"
        # 如果连 segments 都没有，再使用 words，但 build_caption_segments_from_words 内还有单条兜底。
        word_segments = build_caption_segments_from_words(words)
        return word_segments, fallback_text, f"🌐 已使用 API 语音识别（words 时间戳异常且无 segment 可回退，已启用兜底裁剪：{words_reason}）"

    segments = normalize_asr_segments(api_segments)
    if used_word_request:
        return segments, fallback_text, "🌐 已使用 API 语音识别（接口未返回 words，已回退 segment 时间轴）"
    return segments, fallback_text, "🌐 已使用 API 语音识别（segment 时间轴）"


def transcribe_with_local(audio_path, local_model_name, local_language):
    model = get_local_asr_model(local_model_name)

    language = None if not local_language or local_language == "auto" else local_language

    kwargs = {
        "beam_size": 1,
        "vad_filter": True,
        "vad_parameters": {
            "min_silence_duration_ms": 500
        },
        "condition_on_previous_text": False
    }

    if language:
        kwargs["language"] = language

    log(f"开始本地 ASR: model={local_model_name}, language={local_language}")
    segments_gen, info = model.transcribe(audio_path, **kwargs)

    segments = []
    for seg in segments_gen:
        segments.append({
            "start": float(seg.start),
            "end": float(seg.end),
            "text": str(seg.text).strip()
        })

    detected = getattr(info, "language", "unknown")
    probability = getattr(info, "language_probability", 0)

    log(f"本地 ASR 完成: segments={len(segments)}, language={detected}, prob={probability:.2f}")

    return segments, "", (
        f"🖥️ 已使用本地 faster-whisper 识别\n"
        f"模型: {local_model_name} / CPU int8 / {LOCAL_ASR_CPU_THREADS} threads\n"
        f"检测语言: {detected} / 置信度: {probability:.2f}"
    )


MODAL_ASR_MODE_AUTO = "自动：小视频 API / 大视频 Modal GPU"


MODAL_ASR_MODE_FORCE = "强制 Modal GPU"


MODAL_ASR_APP_NAME = os.environ.get("MODAL_ASR_APP_NAME", "auto-editor-modal-asr")


MODAL_ASR_FUNCTION_NAME = os.environ.get("MODAL_ASR_FUNCTION_NAME", "transcribe_audio_bytes")


MODAL_ASR_TIMEOUT_SEC = int(os.environ.get("MODAL_ASR_TIMEOUT_SEC", "3600"))


MODAL_ASR_MAX_INLINE_MB = float(os.environ.get("MODAL_ASR_MAX_INLINE_MB", "180"))


def _asr_engine_label(engine):
    return {
        "api": "API",
        "local": "本地",
        "modal": "Modal GPU"
    }.get(engine, str(engine))


def transcribe_with_modal(audio_path, modal_model_name, local_language):
    """
    把已经抽取好的 16kHz 单声道 FLAC 发送到已部署的 Modal GPU worker。
    这只是新增选项：如果不选择 Modal，原有 API/本地 faster-whisper 完全不受影响。
    """
    try:
        import modal
    except Exception as e:
        raise RuntimeError(
            "当前 Python 环境未安装 modal，无法调用 Modal GPU ASR。\n"
            "请在本机 venv 执行：python -m pip install -U modal\n"
            "并执行：python -m modal setup\n"
            f"原始错误: {e}"
        )

    if not os.path.exists(audio_path):
        raise RuntimeError(f"Modal ASR 输入音频不存在: {audio_path}")

    audio_mb = os.path.getsize(audio_path) / 1024 / 1024
    if audio_mb > MODAL_ASR_MAX_INLINE_MB:
        raise RuntimeError(
            f"抽取后的 FLAC 为 {audio_mb:.1f}MB，超过 MODAL_ASR_MAX_INLINE_MB={MODAL_ASR_MAX_INLINE_MB:.1f}MB。\n"
            "可先把环境变量 MODAL_ASR_MAX_INLINE_MB 调大，或改用 API/本地模式。"
        )

    model_name = (modal_model_name or LOCAL_ASR_DEFAULT_MODEL or "small").strip()
    language = None if not local_language or local_language == "auto" else local_language

    started = time.time()
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    log(
        "开始 Modal GPU ASR: "
        f"app={MODAL_ASR_APP_NAME}, function={MODAL_ASR_FUNCTION_NAME}, "
        f"model={model_name}, language={local_language}, audio={audio_mb:.2f}MB"
    )

    fn = modal.Function.from_name(MODAL_ASR_APP_NAME, MODAL_ASR_FUNCTION_NAME)
    try:
        fn = fn.with_options(timeout=MODAL_ASR_TIMEOUT_SEC)
    except Exception:
        # 兼容旧 SDK：没有 with_options 时直接 remote。
        pass

    result = fn.remote(
        audio_bytes,
        filename=os.path.basename(audio_path),
        model_name=model_name,
        language=language,
        beam_size=1,
        vad_filter=True
    )

    elapsed = time.time() - started
    if not isinstance(result, dict):
        raise RuntimeError(f"Modal ASR 返回格式异常: {type(result)}")
    if not result.get("ok", False):
        raise RuntimeError(result.get("error") or "Modal ASR 未返回成功状态")

    raw_segments = result.get("segments") or []
    words = result.get("words") or []
    fallback_text = result.get("text") or ""
    meta = result.get("meta") or {}

    if words:
        words_ok, words_reason = validate_word_timestamps(words, meta.get("duration"))
        if words_ok:
            word_segments = build_caption_segments_from_words(words)
            caption_ok, caption_reason = validate_caption_segments_for_srt(word_segments, meta.get("duration"))
            if caption_ok:
                return word_segments, fallback_text, (
                    "☁️ 已使用 Modal GPU faster-whisper（word 时间戳短字幕模式）\n"
                    f"模型: {model_name} / device=cuda / compute=float16\n"
                    f"语言: {meta.get('language', 'unknown')} / 置信度: {float(meta.get('language_probability', 0) or 0):.2f}\n"
                    f"音频: {audio_mb:.2f}MB / 远程耗时: {float(meta.get('elapsed', elapsed) or elapsed):.1f}s / 总耗时: {elapsed:.1f}s"
                )
            words_reason = f"word 生成字幕异常：{caption_reason}"
        segments = normalize_asr_segments(raw_segments)
        if segments:
            return segments, fallback_text, (
                "☁️ 已使用 Modal GPU faster-whisper（words 异常，已回退 segment 时间轴）\n"
                f"原因: {words_reason}\n"
                f"模型: {model_name} / device=cuda / compute=float16\n"
                f"语言: {meta.get('language', 'unknown')} / 置信度: {float(meta.get('language_probability', 0) or 0):.2f}\n"
                f"音频: {audio_mb:.2f}MB / 远程耗时: {float(meta.get('elapsed', elapsed) or elapsed):.1f}s / 总耗时: {elapsed:.1f}s"
            )

    segments = normalize_asr_segments(raw_segments)
    return segments, fallback_text, (
        "☁️ 已使用 Modal GPU faster-whisper（segment 时间轴）\n"
        f"模型: {model_name} / device=cuda / compute=float16\n"
        f"语言: {meta.get('language', 'unknown')} / 置信度: {float(meta.get('language_probability', 0) or 0):.2f}\n"
        f"音频: {audio_mb:.2f}MB / 远程耗时: {float(meta.get('elapsed', elapsed) or elapsed):.1f}s / 总耗时: {elapsed:.1f}s"
    )


def choose_asr_engine(asr_mode, audio_path, duration):
    if asr_mode == "强制 API":
        return "api"

    if asr_mode == "强制本地":
        return "local"

    if asr_mode == MODAL_ASR_MODE_FORCE:
        return "modal"

    audio_mb = os.path.getsize(audio_path) / 1024 / 1024

    if audio_mb <= ASR_AUTO_API_MAX_FILE_MB and duration <= ASR_AUTO_API_MAX_DURATION_SEC:
        return "api"

    if asr_mode == MODAL_ASR_MODE_AUTO:
        return "modal"

    return "local"


def transcribe_auto(input_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language):
    """
    统一 ASR 入口：自动选择 API 或本地。
    返回：segments, fallback_text, log_text
    """
    tmp_audio = os.path.join(LOCAL_TMP_DIR, f"asr_{os.getpid()}_{int(time.time() * 1000)}.flac")

    try:
        ok, msg = extract_audio_for_asr(input_path, tmp_audio)
        if not ok:
            return [], "", msg

        duration = get_video_duration(input_path)
        audio_mb = os.path.getsize(tmp_audio) / 1024 / 1024

        engine = choose_asr_engine(asr_mode, tmp_audio, duration)

        route_log = (
            f"🧠 ASR 调度模式: {asr_mode}\n"
            f"🎧 抽取后音频: {audio_mb:.2f} MB / 时长 {duration:.1f}s\n"
            f"🚦 实际选择: {_asr_engine_label(engine)}"
        )

        log(route_log.replace("\n", " | "))

        if engine == "api":
            try:
                segments, fallback_text, api_log = transcribe_with_api(tmp_audio, api_url, api_key, api_model, local_language)
                return segments, fallback_text, f"{route_log}\n{api_log}"
            except Exception as e:
                # 小视频自动模式下，如果 API 失败，不再立刻回退到本地模型。
                # 原因：本地 faster-whisper 第一次运行会联网下载模型；网络不稳时会把整个导出任务拖成 error。
                # 大视频仍会按自动策略直接走本地。
                if asr_mode == "强制 API":
                    return [], "", f"{route_log}\n⚠️ 强制 API 失败: {str(e)}"

                return [], "", (
                    f"{route_log}\n"
                    f"⚠️ API 识别失败，已跳过本地回退，避免在线下载本地模型导致整个任务失败。\n"
                    f"API 错误: {str(e)}\n"
                    f"如果要离线本地识别，请先预下载 faster-whisper 模型，或在字幕识别方式里选择【强制本地】。"
                )

        if engine == "modal":
            try:
                segments, fallback_text, modal_log = transcribe_with_modal(tmp_audio, local_model_name, local_language)
                return segments, fallback_text, f"{route_log}\n{modal_log}"
            except Exception as e:
                if asr_mode == MODAL_ASR_MODE_FORCE:
                    return [], "", f"{route_log}\n⚠️ 强制 Modal GPU 失败: {str(e)}"
                log(f"Modal GPU ASR 失败，自动回退本地: {e}")
                try:
                    segments, fallback_text, local_log = transcribe_with_local(tmp_audio, local_model_name, local_language)
                    return segments, fallback_text, (
                        f"{route_log}\n"
                        f"⚠️ Modal GPU ASR 失败，已自动回退本地 faster-whisper。\n"
                        f"Modal 错误: {str(e)}\n\n{local_log}"
                    )
                except Exception as local_e:
                    return [], "", (
                        f"{route_log}\n"
                        f"⚠️ Modal GPU ASR 失败: {str(e)}\n"
                        f"⚠️ 本地回退也失败: {str(local_e)}"
                    )

        try:
            segments, fallback_text, local_log = transcribe_with_local(tmp_audio, local_model_name, local_language)
            return segments, fallback_text, f"{route_log}\n{local_log}"
        except Exception as e:
            return [], "", (
                f"{route_log}\n"
                f"⚠️ 本地 ASR 失败: {str(e)}\n"
                f"如果这是第一次使用本地模型，请先保证服务器可以访问 HuggingFace，或提前把模型缓存到本机。"
            )

    except Exception as e:
        return [], "", f"⚠️ ASR 发生异常: {str(e)}"

    finally:
        if os.path.exists(tmp_audio):
            os.remove(tmp_audio)


def _audio_db(chunk):
    try:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.size == 0:
            return -120.0
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        return 20.0 * np.log10(rms + 1e-12)
    except Exception:
        return -120.0


def _estimate_noise_floor(audio_data, sr):
    """估算噪声底，用于判断 VAD 漏掉的间隙里是否可能有人声。"""
    try:
        frame = max(1, int(0.05 * sr))
        vals = []
        # 最多抽样 3000 帧，避免很长音频计算过慢。
        step = frame
        max_frames = 3000
        count = 0
        for i in range(0, max(0, len(audio_data) - frame), step):
            vals.append(_audio_db(audio_data[i:i + frame]))
            count += 1
            if count >= max_frames:
                break
        if not vals:
            return -60.0
        return float(np.percentile(vals, 25))
    except Exception:
        return -60.0


def transcribe_final_mp4_for_srt(input_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language, chunk_sec=25.0):
    """
    AI Engine 最终 MP4 生成 SRT 的最终策略：
    - 不使用 VAD；
    - 不做固定短块切片；
    - 不做原片时间轴映射；
    - 直接对最终 MP4 的完整音频做纯 ASR；
    - 优先使用 API 返回的 word-level timestamps 生成短字幕。

    这样能解决 VAD 漏识别导致的“有些画面没有字幕/字幕断层”。
    """
    try:
        duration = get_video_duration(input_path)
        segments, fallback_text, asr_log = transcribe_auto(
            input_path=input_path,
            api_url=api_url,
            api_key=api_key,
            api_model=api_model,
            asr_mode=asr_mode,
            local_model_name=local_model_name,
            local_language=local_language
        )
        logs = [
            "🎯 字幕来源: 最终 MP4 完整音频纯 ASR 识别",
            f"⏱️ 媒体时长: {duration:.1f}s",
            "🧭 时间轴策略: 不使用 VAD、不切块、不重映射；优先使用 ASR word 时间戳。",
            "ℹ️ 这样可以避免 VAD 漏段造成字幕断层。",
            asr_log
        ]
        if segments:
            word_count = sum(1 for x in segments if x.get("_word_ts"))
            if word_count:
                logs.append(f"✅ word 时间戳短字幕模式：生成字幕段 {len(segments)} 条。")
            else:
                logs.append(f"⚠️ 当前接口未返回 words，已使用 segment 时间轴：生成字幕段 {len(segments)} 条。")
        return segments, fallback_text, "\n".join([x for x in logs if x])
    except Exception as e:
        return [], "", f"❌ 最终 MP4 纯 ASR 生成字幕失败: {str(e)}"
