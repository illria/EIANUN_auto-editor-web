"""配置：路径/环境变量、日志、API 配置读写、LLM 端点解析。"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from urllib.parse import urlparse, urlunparse





def _env_path(name, default):
    """环境变量覆盖路径配置：没设或为空时用默认值。"""
    v = os.environ.get(name, "").strip()
    return v if v else default


NAS_ROOT = _env_path("AUTOEDITOR_NAS_ROOT", "/mnt/nas_videos")


NAS_INPUT_DIR = _env_path("AUTOEDITOR_NAS_INPUT_DIR", os.path.join(NAS_ROOT, "input"))


NAS_OUTPUT_DIR = _env_path("AUTOEDITOR_NAS_OUTPUT_DIR", os.path.join(NAS_ROOT, "output"))


FINISHED_VIDEO_ROOT = _env_path("AUTOEDITOR_FINISHED_VIDEO_ROOT", os.path.join(NAS_ROOT, "成品视频"))


MAC_NAS_ROOT = _env_path("AUTOEDITOR_MAC_NAS_ROOT", "/Volumes/videos")


def to_mac_path(path):
    """NAS 侧路径 -> Mac 剪映里看到的挂载路径（XML 的 pathurl 用）。"""
    p = str(path)
    if p.startswith(NAS_ROOT):
        return MAC_NAS_ROOT + p[len(NAS_ROOT):]
    return p


def get_ai_export_dir(selected_file_or_base):
    """为 AI 导出创建独立输出文件夹，避免 /output 根目录混乱。"""
    base = os.path.splitext(os.path.basename(str(selected_file_or_base)))[0]
    if base.endswith("_AI_EXPORT"):
        folder_name = base
    else:
        folder_name = f"{base}_AI_EXPORT"
    folder_path = os.path.join(NAS_OUTPUT_DIR, folder_name)
    os.makedirs(folder_path, exist_ok=True)
    return folder_path


def get_ai_export_path(selected_file_or_base, ext, prefer_existing=False):
    """返回 AI 导出文件路径。优先使用新结构 /output/base_AI_EXPORT/base_AI_EXPORT.ext。
    prefer_existing=True 时，兼容查找旧版 /output/base_AI_EXPORT.ext。
    """
    base = os.path.splitext(os.path.basename(str(selected_file_or_base)))[0]
    if base.endswith("_AI_EXPORT"):
        stem = base
        plain_base = base[:-10] if base.endswith("_AI_EXPORT") else base
    else:
        stem = f"{base}_AI_EXPORT"
        plain_base = base
    ext = str(ext).lstrip('.')
    folder = get_ai_export_dir(plain_base)
    new_path = os.path.join(folder, f"{stem}.{ext}")
    old_path = os.path.join(NAS_OUTPUT_DIR, f"{stem}.{ext}")
    if prefer_existing:
        if os.path.exists(new_path):
            return new_path
        if os.path.exists(old_path):
            return old_path
    return new_path


# 默认 = 包目录的上一级（app_nas.py 所在目录：/opt/auto-editor-web）
APP_DIR = _env_path("AUTOEDITOR_APP_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


RUNTIME_DIR = os.path.join(APP_DIR, "runtime")


LOCAL_TMP_DIR = os.path.join(APP_DIR, "tmp")


AUTO_EDITOR_BIN = _env_path("AUTOEDITOR_BIN", os.path.join(APP_DIR, "venv", "bin", "auto-editor"))


FFMPEG_BIN = _env_path("AUTOEDITOR_FFMPEG_BIN", "/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else "ffmpeg")


FFPROBE_BIN = _env_path("AUTOEDITOR_FFPROBE_BIN", "/usr/bin/ffprobe" if os.path.exists("/usr/bin/ffprobe") else "ffprobe")


def log(msg):
    logging.info(str(msg))


CPU_COUNT = os.cpu_count() or 4


LOCAL_ASR_CPU_THREADS = min(4, CPU_COUNT)


LOCAL_ASR_DEVICE = "cpu"


LOCAL_ASR_COMPUTE_TYPE = "int8"


LOCAL_ASR_NUM_WORKERS = 1


LOCAL_ASR_DEFAULT_MODEL = "base"


ASR_AUTO_API_MAX_FILE_MB = 24.0


ASR_AUTO_API_MAX_DURATION_SEC = 20 * 60


MEMORY_TMP_DIR = _env_path("AUTOEDITOR_MEM_TMP_DIR", "/dev/shm/autoeditor")


AUTO_EDITOR_TEMP_DIR = MEMORY_TMP_DIR if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else os.path.join(LOCAL_TMP_DIR, "autoeditor")


VAAPI_DEVICE = _env_path("AUTOEDITOR_VAAPI_DEVICE", "/dev/dri/renderD128")


VAAPI_DRIVER_NAME = _env_path("AUTOEDITOR_VAAPI_DRIVER", "iHD")


SRT_DIR = os.path.join(NAS_INPUT_DIR, "srt")


CONFIG_FILE = os.path.join(APP_DIR, "api_config.json")


def get_auto_editor_bin():
    """
    systemd 环境里 PATH 经常不完整，所以优先使用绝对路径。
    """
    if os.path.exists(AUTO_EDITOR_BIN):
        return AUTO_EDITOR_BIN

    found = shutil.which("auto-editor")
    if found:
        return found

    return None


def load_config():
    default = {
        "url": "https://api.groq.com/openai/v1/audio/transcriptions",
        "model": "whisper-large-v3",
        "key": "",
        "llm_url": "https://api.openai.com",
        "llm_provider": "自动识别",
        "llm_model": "gpt-5.5",
        "llm_key": "",
        "llm_clip_batch_size": 8,
        "llm_srt_batch_size": 6,
        "cover_llm_url": "",
        "cover_llm_provider": "自动识别",
        "cover_llm_model": "",
        "cover_llm_key": "",
        "title_llm_url": "",
        "title_llm_provider": "自动识别",
        "title_llm_model": "",
        "title_llm_key": "",
        "title_search_provider": "关闭",
        "title_search_url": "",
        "title_search_key": "",
        "title_search_scope": "YouTube + 全网",
        "title_search_max_results": 6,
        "image_api_mode": "Responses image tool",
        "image_response_model": "gpt-5.5",
        "image_url": "https://api.openai.com",
        "image_model": "gpt-image-2",
        "image_key": ""
    }
    try:
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return {**default, **json.load(f)}
    except Exception:
        pass
    return default


def save_config(url, model, key):
    try:
        cfg = load_config()
        cfg.update({"url": url, "model": model, "key": key})
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return "✅ 字幕 API 配置已永久保存！"
    except Exception as e:
        return f"❌ 保存失败: {e}"


LLM_PROVIDER_CHOICES = [
    "自动识别",
    "OpenAI兼容",
    "Gemini官方",
    "Anthropic/Claude官方",
    "MiniMax官方/旧版",
    "完整URL(OpenAI请求体)"
]


def ensure_url_scheme(raw_url):
    raw = (raw_url or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw
    return raw.rstrip("/")


def detect_llm_provider(llm_model, llm_url="", llm_provider="自动识别"):
    """
    根据用户显式选择优先，其次用模型名/域名做兜底判断。
    注意：很多中转站会把 Gemini/Claude/MiniMax 都统一成 OpenAI-compatible；
    这种情况下请选择“OpenAI兼容”，不要用官方协议。
    """
    provider = (llm_provider or "自动识别").strip()
    if provider and provider != "自动识别":
        return provider

    m = (llm_model or "").lower()
    u = (llm_url or "").lower()

    if "generativelanguage.googleapis.com" in u or "googleapis.com" in u or "gemini" in m:
        return "Gemini官方"
    if "anthropic" in u or "claude" in m or "opus" in m or "sonnet" in m or "haiku" in m:
        return "Anthropic/Claude官方"
    if "minimax" in u or "abab" in m or "minimax" in m:
        return "MiniMax官方/旧版"
    return "OpenAI兼容"


def normalize_openai_compatible_chat_url(raw_url):
    raw = ensure_url_scheme(raw_url)
    if not raw:
        return ""
    parsed = urlparse(raw)
    path = (parsed.path or "").rstrip("/")

    if path.endswith("/chat/completions"):
        final_path = path
    elif path.endswith("/v1"):
        final_path = path + "/chat/completions"
    elif path in ("", "/"):
        final_path = "/v1/chat/completions"
    else:
        final_path = path + "/v1/chat/completions"
    return urlunparse((parsed.scheme, parsed.netloc, final_path, "", "", ""))


def normalize_gemini_url(raw_url, llm_model):
    raw = ensure_url_scheme(raw_url) or "https://generativelanguage.googleapis.com"
    model = (llm_model or "gemini-2.0-flash").strip()
    if model.startswith("models/"):
        model_part = model
    else:
        model_part = "models/" + model

    if ":generateContent" in raw:
        return raw

    parsed = urlparse(raw)
    path = (parsed.path or "").rstrip("/")
    if path.endswith("/v1beta"):
        final_path = path + f"/{model_part}:generateContent"
    elif path.endswith("/v1"):
        final_path = path + f"/{model_part}:generateContent"
    elif path in ("", "/"):
        final_path = f"/v1beta/{model_part}:generateContent"
    else:
        final_path = path + f"/v1beta/{model_part}:generateContent"
    return urlunparse((parsed.scheme, parsed.netloc, final_path, "", "", ""))


def normalize_anthropic_url(raw_url):
    raw = ensure_url_scheme(raw_url) or "https://api.anthropic.com"
    parsed = urlparse(raw)
    path = (parsed.path or "").rstrip("/")
    if path.endswith("/messages"):
        final_path = path
    elif path.endswith("/v1"):
        final_path = path + "/messages"
    elif path in ("", "/"):
        final_path = "/v1/messages"
    else:
        final_path = path + "/v1/messages"
    return urlunparse((parsed.scheme, parsed.netloc, final_path, "", "", ""))


def normalize_minimax_url(raw_url):
    """
    MiniMax 历史上有官方 ChatCompletion v2 路径，也有很多中转站提供 OpenAI-compatible。
    这里的“MiniMax官方/旧版”按 /v1/text/chatcompletion_v2 补全；
    如果你的中转站是 OpenAI-compatible，请选择 OpenAI兼容。
    """
    raw = ensure_url_scheme(raw_url) or "https://api.minimax.chat"
    parsed = urlparse(raw)
    path = (parsed.path or "").rstrip("/")
    if path.endswith("/chatcompletion_v2") or path.endswith("/chat/completions"):
        final_path = path
    elif path.endswith("/v1"):
        final_path = path + "/text/chatcompletion_v2"
    elif path in ("", "/"):
        final_path = "/v1/text/chatcompletion_v2"
    else:
        final_path = path + "/v1/text/chatcompletion_v2"
    return urlunparse((parsed.scheme, parsed.netloc, final_path, "", "", ""))


def resolve_llm_endpoint(llm_url, llm_model, llm_provider="自动识别"):
    provider = detect_llm_provider(llm_model, llm_url, llm_provider)
    if provider == "Gemini官方":
        return provider, normalize_gemini_url(llm_url, llm_model)
    if provider == "Anthropic/Claude官方":
        return provider, normalize_anthropic_url(llm_url)
    if provider == "MiniMax官方/旧版":
        return provider, normalize_minimax_url(llm_url)
    if provider == "完整URL(OpenAI请求体)":
        return provider, ensure_url_scheme(llm_url)
    return "OpenAI兼容", normalize_openai_compatible_chat_url(llm_url)


def llm_url_preview_text(llm_url, llm_model="", llm_provider="自动识别"):
    provider, final_url = resolve_llm_endpoint(llm_url, llm_model, llm_provider)
    if not final_url:
        return (
            "小提示：可只填根地址。OpenAI兼容会补 `/v1/chat/completions`；"
            "Gemini官方会补 `/v1beta/models/{model}:generateContent`；"
            "Claude官方会补 `/v1/messages`；MiniMax官方/旧版会补 `/v1/text/chatcompletion_v2`。"
        )
    return f"小提示：识别协议：**{provider}**；实际请求接口会是：`{final_url}`"


def save_llm_config(llm_url, llm_provider, llm_model, llm_key, llm_clip_batch_size=8, llm_srt_batch_size=6):
    try:
        cfg = load_config()
        provider, final_url = resolve_llm_endpoint(llm_url, llm_model, llm_provider)
        cfg.update({
            "llm_url": llm_url,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_key": llm_key,
            "llm_clip_batch_size": max(1, int(float(llm_clip_batch_size or 8))),
            "llm_srt_batch_size": max(1, int(float(llm_srt_batch_size or 6)))
        })
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return (
            f"✅ 对话大模型配置已永久保存！\n\n"
            f"识别协议：`{provider}`\n实际请求接口：`{final_url}`\n"
            f"智能剪辑批次：`{cfg.get('llm_clip_batch_size')}`；字幕纠错批次：`{cfg.get('llm_srt_batch_size')}`"
        )
    except Exception as e:
        return f"❌ 保存失败: {e}"


# ---- 初始化副作用 ----
os.makedirs(RUNTIME_DIR, exist_ok=True)
os.makedirs(LOCAL_TMP_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True
)
os.makedirs(AUTO_EDITOR_TEMP_DIR, exist_ok=True)
os.environ.setdefault("LIBVA_DRIVER_NAME", VAAPI_DRIVER_NAME)
os.environ.setdefault("OMP_NUM_THREADS", str(LOCAL_ASR_CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(LOCAL_ASR_CPU_THREADS))
os.makedirs(SRT_DIR, exist_ok=True)
