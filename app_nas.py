import gradio as gr
import subprocess
import os
import xml.etree.ElementTree as ET
import torch
import soundfile as sf
import numpy as np
import requests
import json
import re
import shutil
import sys
import time
import logging
import tempfile
import zipfile
from urllib.parse import urlparse, urlunparse
import threading
import uuid
import select
import base64

# --- 配置你的 NAS 路径：只放最终产物，不放状态/临时文件 ---
NAS_INPUT_DIR = "/mnt/nas_videos/input"
NAS_OUTPUT_DIR = "/mnt/nas_videos/output"
FINISHED_VIDEO_ROOT = "/mnt/nas_videos/成品视频"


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

# --- 本地应用运行目录：进度状态、锁、临时文件都放这里，避免写入 NAS/SMB 导致卡顿或 .smbdelete 残留 ---
APP_DIR = "/opt/auto-editor-web"
RUNTIME_DIR = os.path.join(APP_DIR, "runtime")
LOCAL_TMP_DIR = os.path.join(APP_DIR, "tmp")
os.makedirs(RUNTIME_DIR, exist_ok=True)
os.makedirs(LOCAL_TMP_DIR, exist_ok=True)

# --- systemd 下建议使用绝对路径 ---
AUTO_EDITOR_BIN = "/opt/auto-editor-web/venv/bin/auto-editor"

# ffmpeg / ffprobe 路径，优先使用系统常见绝对路径
FFMPEG_BIN = "/usr/bin/ffmpeg" if os.path.exists("/usr/bin/ffmpeg") else "ffmpeg"
FFPROBE_BIN = "/usr/bin/ffprobe" if os.path.exists("/usr/bin/ffprobe") else "ffprobe"

# ================= 日志与性能配置 =================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True
)

def log(msg):
    logging.info(str(msg))

# systemd 下让 Python / 数值库尽量按当前机器实际 CPU 核数跑，避免过量线程导致更慢和 swap
CPU_COUNT = os.cpu_count() or 4
LOCAL_ASR_CPU_THREADS = min(4, CPU_COUNT)
LOCAL_ASR_DEVICE = "cpu"
LOCAL_ASR_COMPUTE_TYPE = "int8"
LOCAL_ASR_NUM_WORKERS = 1
LOCAL_ASR_DEFAULT_MODEL = "base"

# 自动字幕策略：抽取后的 FLAC 音频小于 24MB 且时长不超过 20 分钟，优先走 API；否则本地
ASR_AUTO_API_MAX_FILE_MB = 24.0
ASR_AUTO_API_MAX_DURATION_SEC = 20 * 60

# 只用于 FFmpeg filter 脚本和少量日志，不存放大视频文件。
# 优先放内存盘，减少本机硬盘写入；如果 /dev/shm 不可用，再退回应用 tmp。
MEMORY_TMP_DIR = "/dev/shm/autoeditor"
AUTO_EDITOR_TEMP_DIR = MEMORY_TMP_DIR if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else os.path.join(LOCAL_TMP_DIR, "autoeditor")
os.makedirs(AUTO_EDITOR_TEMP_DIR, exist_ok=True)

# Intel 核显硬件编码：你的机器已验证 iHD + /dev/dri/renderD128 可用。
VAAPI_DEVICE = "/dev/dri/renderD128"
VAAPI_DRIVER_NAME = "iHD"

# 让 systemd / FFmpeg 默认使用 iHD VAAPI 驱动
os.environ.setdefault("LIBVA_DRIVER_NAME", VAAPI_DRIVER_NAME)

os.environ.setdefault("OMP_NUM_THREADS", str(LOCAL_ASR_CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(LOCAL_ASR_CPU_THREADS))

_LOCAL_ASR_MODEL_CACHE = {}

# ================= 后台任务与持久化进度 =================
# Gradio 默认进度只存在于当前浏览器连接；切换网页/刷新/断线会丢。
# 这里把长任务进度写到本地运行目录，NAS 只放最终输出文件。
JOB_STATE_FILE = os.path.join(RUNTIME_DIR, "autoeditor_current_job.json")
JOB_LOG_FILE = os.path.join(RUNTIME_DIR, "autoeditor_current_job.log")
JOB_LOCK = threading.Lock()
CURRENT_WORKER = None


def now_text():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def load_job_state():
    try:
        if os.path.exists(JOB_STATE_FILE):
            with open(JOB_STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        log(f"读取任务状态失败: {e}")
    return None


def save_job_state(state):
    try:
        with JOB_LOCK:
            state["updated_at"] = now_text()
            atomic_write_json(JOB_STATE_FILE, state)
    except Exception as e:
        log(f"保存任务状态失败: {e}")


def update_job_state(job_id, percent=None, title=None, detail=None, status=None, file_path=None, result_text=None):
    state = load_job_state() or {}
    if state.get("job_id") != job_id:
        return
    if percent is not None:
        state["percent"] = max(0, min(100, int(percent)))
    if title is not None:
        state["title"] = str(title)
    if detail is not None:
        state["detail"] = str(detail)
    if status is not None:
        state["status"] = str(status)
    if file_path is not None:
        state["file_path"] = file_path
    if result_text is not None:
        state["result_text"] = str(result_text)
    save_job_state(state)


class PersistentProgress:
    """兼容 gr.Progress 的最小进度对象，把进度写入 JSON 文件。"""

    def __init__(self, job_id):
        self.job_id = job_id

    def __call__(self, value=None, desc=None, *args, **kwargs):
        percent = None
        if value is not None:
            try:
                v = float(value)
                percent = int(v * 100) if v <= 1.0 else int(v)
            except Exception:
                percent = None
        update_job_state(
            self.job_id,
            percent=percent,
            title=desc or None,
            detail=desc or None,
            status="running"
        )


# ================= 新增：独立 SRT 目录与 API 配置逻辑 =================
SRT_DIR = os.path.join(NAS_INPUT_DIR, "srt")
os.makedirs(SRT_DIR, exist_ok=True)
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


def _join_suffix(base, suffix):
    base = ensure_url_scheme(base)
    if not base:
        return ""
    return base.rstrip("/") + suffix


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

def _compact_error_text(text, max_len=700):
    """把中转站/Cloudflare 的 HTML 错误压短，避免把界面日志刷爆。"""
    if text is None:
        return ""
    s = str(text).replace("\r", " ").replace("\n", " ").strip()
    while "  " in s:
        s = s.replace("  ", " ")
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


def _llm_test_request(provider, final_url, llm_key, llm_model):
    """按不同协议构造一个最小连通性测试请求。"""
    headers = {"Content-Type": "application/json"}
    test_prompt = "请只返回一个 JSON 对象：{\"ok\":true,\"reply\":\"OK\"}。不要输出 Markdown，不要输出解释。"

    if provider == "Gemini官方":
        headers["x-goog-api-key"] = llm_key
        data = {
            "contents": [
                {"role": "user", "parts": [{"text": test_prompt}]}
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 80,
                "response_mime_type": "application/json"
            }
        }
    elif provider == "Anthropic/Claude官方":
        headers["x-api-key"] = llm_key
        headers["anthropic-version"] = "2023-06-01"
        data = {
            "model": llm_model,
            "max_tokens": 80,
            "temperature": 0,
            "system": "你是 API 连通性测试助手。",
            "messages": [{"role": "user", "content": test_prompt}]
        }
    elif provider == "MiniMax官方/旧版":
        headers["Authorization"] = f"Bearer {llm_key}"
        data = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": "你是 API 连通性测试助手。"},
                {"role": "user", "content": test_prompt}
            ],
            "temperature": 0,
            "tokens_to_generate": 80
        }
    else:
        # OpenAI兼容 / 完整URL(OpenAI请求体)
        headers["Authorization"] = f"Bearer {llm_key}"
        data = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": "你是 API 连通性测试助手。"},
                {"role": "user", "content": test_prompt}
            ],
            "temperature": 0,
            "max_tokens": 80
        }
    return headers, data


def _test_one_llm_provider(llm_url, llm_key, llm_model, provider, timeout=35):
    provider, final_url = resolve_llm_endpoint(llm_url, llm_model, provider)
    headers, data = _llm_test_request(provider, final_url, llm_key, llm_model)
    started = time.time()
    try:
        res = requests.post(final_url, headers=headers, json=data, timeout=timeout)
        elapsed = time.time() - started
        if res.status_code != 200:
            return {
                "ok": False,
                "provider": provider,
                "url": final_url,
                "elapsed": elapsed,
                "error": f"HTTP {res.status_code}: {_compact_error_text(res.text)}"
            }
        try:
            payload = res.json()
        except Exception:
            return {
                "ok": False,
                "provider": provider,
                "url": final_url,
                "elapsed": elapsed,
                "error": f"返回不是 JSON: {_compact_error_text(res.text)}"
            }
        content = _extract_text_from_llm_payload(payload)
        preview = _compact_error_text(content, max_len=180)
        # 只要能拿到非空文本，就认为连通性通过；JSON 严格性留给业务调用再校验。
        if preview:
            return {
                "ok": True,
                "provider": provider,
                "url": final_url,
                "elapsed": elapsed,
                "preview": preview
            }
        return {
            "ok": False,
            "provider": provider,
            "url": final_url,
            "elapsed": elapsed,
            "error": f"HTTP 200 但没有解析到文本: {_compact_error_text(json.dumps(payload, ensure_ascii=False))}"
        }
    except Exception as e:
        elapsed = time.time() - started
        return {
            "ok": False,
            "provider": provider,
            "url": final_url,
            "elapsed": elapsed,
            "error": _compact_error_text(str(e))
        }


def _llm_provider_test_order(llm_url, llm_model, llm_provider):
    """自动识别时按最可能成功的顺序测试，避免一次点按钮消耗太多请求。"""
    selected = (llm_provider or "自动识别").strip()
    if selected and selected != "自动识别":
        return [selected]

    detected = detect_llm_provider(llm_model, llm_url, "自动识别")
    order = []
    for x in [detected, "OpenAI兼容"]:
        if x and x not in order:
            order.append(x)

    raw = (llm_url or "").lower()
    # 只有用户看起来填了完整接口时，才尝试完整URL，避免根域名被误打到首页。
    if any(k in raw for k in ["/v1/", "completions", "generatecontent", "/messages", "chatcompletion"]):
        if "完整URL(OpenAI请求体)" not in order:
            order.append("完整URL(OpenAI请求体)")

    # 如果模型名/域名明显像官方接口，再补对应官方协议。
    m = (llm_model or "").lower()
    if ("gemini" in m or "googleapis" in raw) and "Gemini官方" not in order:
        order.append("Gemini官方")
    if any(k in m for k in ["claude", "opus", "sonnet", "haiku"]) or "anthropic" in raw:
        if "Anthropic/Claude官方" not in order:
            order.append("Anthropic/Claude官方")
    if any(k in m for k in ["minimax", "abab"]) or "minimax" in raw:
        if "MiniMax官方/旧版" not in order:
            order.append("MiniMax官方/旧版")

    # 最多自动测试 4 种，避免误消耗。
    return order[:4]


def test_llm_connectivity(llm_url, llm_provider, llm_model, llm_key):
    """UI 按钮：测试对话大模型接口是否能被当前配置正常调用。"""
    if not llm_url or not llm_model or not llm_key:
        return "❌ 请先填写对话大模型地址、模型名称和 API Key。"

    attempts = _llm_provider_test_order(llm_url, llm_model, llm_provider)
    lines = [
        "### 🔌 对话大模型连通性测试",
        f"模型：`{llm_model}`",
        f"测试策略：`{llm_provider or '自动识别'}`",
        "说明：这里只发送一句最小测试请求；通过代表接口/Key/模型基本可用，但长文本请求仍可能因中转站超时、额度、Cloudflare 520/524 而失败。",
        ""
    ]

    first_success = None
    for idx, provider in enumerate(attempts, 1):
        r = _test_one_llm_provider(llm_url, llm_key, llm_model, provider)
        if r.get("ok"):
            lines.append(f"✅ **测试 {idx} 成功**")
            lines.append(f"- 协议：`{r['provider']}`")
            lines.append(f"- 实际请求接口：`{r['url']}`")
            lines.append(f"- 耗时：`{r['elapsed']:.1f}s`")
            lines.append(f"- 返回预览：`{r.get('preview','')}`")
            first_success = r
            break
        else:
            lines.append(f"❌ **测试 {idx} 失败**")
            lines.append(f"- 协议：`{r['provider']}`")
            lines.append(f"- 实际请求接口：`{r['url']}`")
            lines.append(f"- 耗时：`{r['elapsed']:.1f}s`")
            lines.append(f"- 错误：`{r.get('error','未知错误')}`")
            lines.append("")

    if first_success:
        lines.append("建议：保存配置后再启用智能剪辑/字幕纠错。若正式任务仍 520/524，请在界面把【每批片段数/每批字幕数】调小到 3-5，或换更稳定的中转通道。")
    else:
        lines.append("没有测试成功的协议。请检查：模型名是否在中转站可用、Key 是否有额度、协议是否选对、URL 是否能从服务器访问。")

    return "\n".join(lines)

def get_srt_video_list():
    if not os.path.exists(SRT_DIR):
        return ["❌ SRT 目录不存在"]

    files = [
        f for f in os.listdir(SRT_DIR)
        if f.lower().endswith((".mp4", ".mov", ".mkv", ".wav", ".mp3", ".m4a"))
    ]
    files.sort(key=lambda x: os.path.getmtime(os.path.join(SRT_DIR, x)), reverse=True)
    return files if files else ["📂 srt 目录为空"]


# ================= AI 引擎初始化 =================
AI_READY = False
AI_ERROR = ""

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


# ================= 通用工具函数 =================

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



# ================= 自动字幕 ASR：API / 本地 faster-whisper =================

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


def transcribe_with_api(audio_path, api_url, api_key, api_model):
    if not api_key:
        raise RuntimeError("API Key 为空，无法使用 API 识别")

    headers = {"Authorization": f"Bearer {api_key}"}
    base_data = {
        "model": api_model,
        "response_format": "verbose_json",
        "temperature": 0,
        "language": "zh",
        "prompt": "这是一段中文为主、夹杂英文技术词的视频口播或录屏讲解。请准确转写为简体中文，英文软件名、模型名、命令、路径保持原样，不要翻译，不要添加原音频中没有的内容。"
    }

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




# ================= Modal GPU ASR：新增可选云端 faster-whisper，不影响原 API/本地流程 =================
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
                segments, fallback_text, api_log = transcribe_with_api(tmp_audio, api_url, api_key, api_model)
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




def extract_audio_chunk_for_asr(input_path, output_audio_path, start_sec=0.0, duration_sec=30.0):
    """
    为精确 SRT 从最终 MP4 分段抽取音频。
    目的：避免 ASR 返回超长 segment 后再按字数硬拆，导致字幕和实际声音不对应。
    """
    af = "aresample=async=1:first_pts=0,highpass=f=80,lowpass=f=8000,loudnorm=I=-16:TP=-1.5:LRA=11"
    cmd = [
        FFMPEG_BIN,
        "-hide_banner",
        "-i", input_path,
        "-ss", f"{float(start_sec):.3f}",
        "-t", f"{float(duration_sec):.3f}",
        "-vn",
        "-map", "0:a:0?",
        "-af", af,
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "flac",
        output_audio_path,
        "-y"
    ]
    log("ASR 分段音频抽取命令: " + " ".join(cmd))
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0 or not os.path.exists(output_audio_path) or os.path.getsize(output_audio_path) < 1000:
        return False, (
            "❌ ASR 分段音频抽取失败。\n\n"
            f"执行命令:\n{' '.join(cmd)}\n\n"
            f"STDERR:\n{result.stderr}"
        )
    return True, "✅ ASR 分段音频抽取成功"


def transcribe_audio_file_direct(audio_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language):
    """直接识别已抽取好的音频文件，不再二次抽取。"""
    duration = get_video_duration(audio_path)
    engine = choose_asr_engine(asr_mode, audio_path, duration)
    audio_mb = os.path.getsize(audio_path) / 1024 / 1024
    route_log = (
        f"🧠 ASR 调度模式: {asr_mode}\n"
        f"🎧 音频块: {audio_mb:.2f} MB / 时长 {duration:.1f}s\n"
        f"🚦 实际选择: {_asr_engine_label(engine)}"
    )
    if engine == "api":
        try:
            segments, fallback_text, api_log = transcribe_with_api(audio_path, api_url, api_key, api_model)
            return segments, fallback_text, f"{route_log}\n{api_log}"
        except Exception as e:
            if asr_mode == "强制 API":
                return [], "", f"{route_log}\n⚠️ 强制 API 失败: {str(e)}"
            return [], "", (
                f"{route_log}\n"
                f"⚠️ API 识别失败，已跳过本地回退。\nAPI 错误: {str(e)}"
            )
    if engine == "modal":
        try:
            segments, fallback_text, modal_log = transcribe_with_modal(audio_path, local_model_name, local_language)
            return segments, fallback_text, f"{route_log}\n{modal_log}"
        except Exception as e:
            if asr_mode == MODAL_ASR_MODE_FORCE:
                return [], "", f"{route_log}\n⚠️ 强制 Modal GPU 失败: {str(e)}"
            try:
                segments, fallback_text, local_log = transcribe_with_local(audio_path, local_model_name, local_language)
                return segments, fallback_text, (
                    f"{route_log}\n"
                    f"⚠️ Modal GPU ASR 失败，已自动回退本地 faster-whisper。\n"
                    f"Modal 错误: {str(e)}\n\n{local_log}"
                )
            except Exception as local_e:
                return [], "", f"{route_log}\n⚠️ Modal GPU 失败: {str(e)}\n⚠️ 本地回退也失败: {str(local_e)}"

    try:
        segments, fallback_text, local_log = transcribe_with_local(audio_path, local_model_name, local_language)
        return segments, fallback_text, f"{route_log}\n{local_log}"
    except Exception as e:
        return [], "", f"{route_log}\n⚠️ 本地 ASR 失败: {str(e)}"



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


def _add_gap_recovery_windows(vad_windows, audio_data, sr, media_duration, max_gap_chunk=10.0):
    """
    VAD 对齐能解决漂移，但太严格会漏字幕。
    这里对 VAD 窗口之间的空档做轻量补洞：如果空档里不是纯静音，就加入 ASR 窗口。
    这样可以覆盖轻声、句尾、模型漏判的人声，同时仍避免整段长音频一次性 ASR 漂移。
    """
    if not vad_windows:
        return [[0.0, min(media_duration, max_gap_chunk)]] if media_duration > 0 else []

    windows = sorted([[max(0.0, float(s)), min(media_duration, float(e))] for s, e in vad_windows if e > s], key=lambda x: x[0])
    noise_floor = _estimate_noise_floor(audio_data, sr)
    recovered = []

    # 头部、中间、尾部都检查，避免开头第一句话/结尾轻声被 VAD 漏掉。
    boundaries = []
    prev_end = 0.0
    for s, e in windows:
        if s - prev_end >= 1.0:
            boundaries.append([prev_end, s])
        prev_end = max(prev_end, e)
    if media_duration - prev_end >= 1.0:
        boundaries.append([prev_end, media_duration])

    for gs, ge in boundaries:
        # 两侧留一点安全边界，避免和已有 VAD 窗口重叠太多。
        gs = max(0.0, gs)
        ge = min(media_duration, ge)
        if ge <= gs + 0.35:
            continue
        cursor = gs
        while cursor < ge - 0.25:
            end = min(ge, cursor + max_gap_chunk)
            si = max(0, int(cursor * sr))
            ei = min(len(audio_data), int(end * sr))
            chunk = audio_data[si:ei]
            # 均值和峰值同时看；轻声可能均值不高，但局部峰值会高于噪声底。
            mean_db = _audio_db(chunk)
            peak_db = -120.0
            try:
                if len(chunk):
                    peak = float(np.max(np.abs(chunk)))
                    peak_db = 20.0 * np.log10(peak + 1e-12)
            except Exception:
                pass
            # 标准相对宽松：宁可让 ASR 多看一点，也不要漏话。纯静音通常会被挡掉。
            if mean_db >= noise_floor + 2.5 or peak_db >= noise_floor + 10.0:
                recovered.append([cursor, end])
            cursor = end

    if recovered:
        windows.extend(recovered)
        windows.sort(key=lambda x: x[0])
        # 重新合并重叠/贴近窗口。
        merged = []
        for s, e in windows:
            if not merged or s - merged[-1][1] > 0.15:
                merged.append([s, e])
            else:
                merged[-1][1] = max(merged[-1][1], e)
        windows = merged
    return windows

def transcribe_final_mp4_for_srt(input_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language, chunk_sec=25.0):
    """
    专门用于最终 MP4 生成 SRT 的识别：
    - 直接以最终 MP4 为基准；
    - 按 25 秒左右分块识别；
    - 每块 ASR 的时间轴加上块偏移；
    - 减少长 segment 被按文字硬拆造成的错位。
    """
    duration = get_video_duration(input_path)
    if duration <= 0:
        return [], "", "⚠️ 无法读取最终 MP4 时长，不能生成同步 SRT。"

    all_segments = []
    logs = [
        "🎯 字幕来源: 当前媒体音频分段重新识别",
        f"⏱️ 媒体时长: {duration:.1f}s",
        f"✂️ ASR 分块: {chunk_sec:.1f}s/块"
    ]
    start = 0.0
    idx = 0
    while start < duration - 0.05:
        idx += 1
        dur = min(chunk_sec, duration - start)
        tmp_audio = os.path.join(LOCAL_TMP_DIR, f"asr_mp4_chunk_{os.getpid()}_{int(time.time()*1000)}_{idx}.flac")
        try:
            ok, msg = extract_audio_chunk_for_asr(input_path, tmp_audio, start, dur)
            if not ok:
                logs.append(f"⚠️ 第 {idx} 块抽音频失败: {msg}")
                start += chunk_sec
                continue
            segs, fallback, lg = transcribe_audio_file_direct(
                tmp_audio, api_url, api_key, api_model, asr_mode, local_model_name, local_language
            )
            logs.append(f"第 {idx} 块 {start:.1f}-{start+dur:.1f}s: {len(segs)} 条")
            if segs:
                for seg in segs:
                    try:
                        ss = max(0.0, float(seg.get("start", 0.0))) + start
                        ee = max(0.0, float(seg.get("end", 0.0))) + start
                        # 防止 API 返回略超出当前块，避免下一块重叠太多
                        ee = min(ee, start + dur)
                        txt = str(seg.get("text", "")).strip()
                        if txt and ee > ss + 0.05:
                            all_segments.append({"start": ss, "end": ee, "text": txt})
                    except Exception:
                        continue
            elif fallback:
                logs.append(f"⚠️ 第 {idx} 块只返回纯文本，无时间轴，已忽略纯文本。")
        finally:
            try:
                if os.path.exists(tmp_audio):
                    os.remove(tmp_audio)
            except Exception:
                pass
        start += chunk_sec

    # 排序、去重、清理极短/重复片段
    all_segments.sort(key=lambda x: (x["start"], x["end"]))
    cleaned = []
    last_text = ""
    last_end = -1.0
    for seg in all_segments:
        text = _clean_subtitle_text(seg.get("text", ""))
        s0 = float(seg.get("start", 0))
        e0 = float(seg.get("end", 0))
        if not text or e0 <= s0 + 0.08:
            continue
        if text == last_text and s0 < last_end + 0.5:
            # 分块边缘偶尔会重复识别，跳过重复字幕
            continue
        cleaned.append({"start": s0, "end": e0, "text": text})
        last_text = text
        last_end = e0

    logs.append(f"✅ 最终 MP4 分段 ASR 完成: {len(cleaned)} 条字幕")
    return cleaned, "", "\n".join(logs)

def _clean_subtitle_text(text):
    text = str(text or "").replace("\r", " ").replace("\n", " ").strip()
    # 合并多余空白，避免一整段文字在播放器里挤成奇怪格式。
    return " ".join(text.split())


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
        return "❌ 请先选择一个有效视频文件。", None

    base_name = os.path.splitext(selected_file)[0]
    mp4_path = get_ai_export_path(base_name, "mp4", prefer_existing=True)
    srt_path = get_ai_export_path(base_name, "srt", prefer_existing=True)

    if progress:
        progress(5, desc="检查已导出的文件")

    if polish_existing_only:
        if not os.path.exists(srt_path):
            return (
                "❌ 找不到已有 SRT，无法只润色。\n"
                f"预期路径: {srt_path}\n"
                "请先生成 SRT，或关闭【只润色已有 SRT】后从已导出的 MP4 重新识别。"
            ), None
        segments = read_srt_to_segments(srt_path)
        if not segments:
            return f"❌ 已有 SRT 解析失败或内容为空: {srt_path}", None
        status_msg = (
            "♻️ 已进入只润色已有 SRT 模式。\n"
            f"读取已有字幕: {srt_path}\n"
            f"字幕条数: {len(segments)}"
        )
        if not polish_srt_enabled:
            return status_msg + "\n\nℹ️ 未勾选字幕润色，没有需要执行的操作。", srt_path
        if progress:
            progress(45, desc="正在用对话大模型润色已有 SRT")
        polished, polish_log = polish_srt_segments_with_llm(segments, llm_url, llm_key, llm_model, llm_provider, srt_polish_level, llm_srt_batch_size)
        write_srt_segments_raw(polished, srt_path)
        if progress:
            progress(100, desc="已有 SRT 润色完成")
        return (
            f"✅ 已完成已有 SRT 润色并覆盖保存。\n"
            f"🎯 SRT 路径: {srt_path}\n\n"
            f"{polish_log}"
        ), srt_path

    if not os.path.exists(mp4_path):
        return (
            "❌ 找不到上次导出的 MP4，无法复用生成 SRT。\n"
            f"预期路径: {mp4_path}\n\n"
            "请先勾选【生成对应 MP4】跑一次 AI 导出；之后就可以用这个按钮单独重生成字幕。"
        ), None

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
        return (
            f"✅ SRT 已重新生成成功！\n"
            f"🎯 文件已覆盖保存至: {srt_path}\n\n"
            f"{status_msg}"
        ), srt_path

    if fallback_text:
        txt_path = get_ai_export_path(base_name, "txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(fallback_text)
        return (
            f"⚠️ ASR 返回了纯文本但没有时间轴，已保存 TXT。\n"
            f"路径: {txt_path}\n\n"
            f"{status_msg}"
        ), txt_path

    return (
        "❌ 重新生成 SRT 失败，没有拿到有效字幕内容。\n\n"
        f"{status_msg}"
    ), None


# ================= 对话大模型：智能剪辑与字幕文本润色 =================

def _extract_json_from_text(text):
    text = str(text or "").strip()
    if not text:
        raise ValueError("模型没有返回内容")
    try:
        return json.loads(text)
    except Exception:
        pass
    # 兼容模型返回 ```json ... ``` 或前后带说明的情况
    cleaned = text.replace("```json", "```").replace("```JSON", "```")
    if "```" in cleaned:
        parts = cleaned.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("{") or part.startswith("["):
                try:
                    return json.loads(part)
                except Exception:
                    continue
    first_obj = cleaned.find("{")
    first_arr = cleaned.find("[")
    starts = [i for i in [first_obj, first_arr] if i >= 0]
    if not starts:
        raise ValueError("模型返回里找不到 JSON")
    start = min(starts)
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    if end <= start:
        raise ValueError("模型返回 JSON 不完整")
    return json.loads(cleaned[start:end + 1])


def _extract_text_from_llm_payload(payload):
    """兼容 OpenAI / Gemini / Anthropic / MiniMax 以及常见中转响应。"""
    # OpenAI-compatible
    try:
        return payload["choices"][0]["message"]["content"]
    except Exception:
        pass
    try:
        return payload["choices"][0].get("text", "")
    except Exception:
        pass

    # Gemini
    try:
        parts = payload["candidates"][0]["content"].get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts)
        if text:
            return text
    except Exception:
        pass

    # Anthropic Claude
    try:
        content = payload.get("content", [])
        if isinstance(content, list):
            text = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            if text:
                return text
        if isinstance(content, str):
            return content
    except Exception:
        pass

    # MiniMax / misc
    for key in ("reply", "output_text", "text", "message", "response"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val
    try:
        return payload.get("data", {}).get("choices", [])[0].get("message", {}).get("content", "")
    except Exception:
        pass
    return json.dumps(payload, ensure_ascii=False)


def call_chat_llm_json(llm_url, llm_key, llm_model, system_prompt, user_payload, llm_provider="自动识别", timeout=180):
    if not llm_url or not llm_key or not llm_model:
        raise RuntimeError("对话大模型 API URL / Key / Model 未配置完整")
    if not isinstance(user_payload, str):
        user_payload = json.dumps(user_payload, ensure_ascii=False)

    provider, final_llm_url = resolve_llm_endpoint(llm_url, llm_model, llm_provider)
    if not final_llm_url:
        raise RuntimeError("对话大模型 API URL 为空")

    headers = {"Content-Type": "application/json"}

    if provider == "Gemini官方":
        # Google Gemini REST: models/{model}:generateContent
        headers["x-goog-api-key"] = llm_key
        data = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": f"{system_prompt}\n\n{user_payload}"}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "response_mime_type": "application/json"
            }
        }
    elif provider == "Anthropic/Claude官方":
        headers["x-api-key"] = llm_key
        headers["anthropic-version"] = "2023-06-01"
        data = {
            "model": llm_model,
            "max_tokens": 4096,
            "temperature": 0,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_payload}
            ]
        }
    elif provider == "MiniMax官方/旧版":
        headers["Authorization"] = f"Bearer {llm_key}"
        data = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload}
            ],
            "temperature": 0,
            "tokens_to_generate": 4096
        }
    else:
        # OpenAI-compatible / custom full URL using OpenAI request schema
        headers["Authorization"] = f"Bearer {llm_key}"
        data = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload}
            ],
            "temperature": 0
        }

    log(f"LLM 请求接口: {final_llm_url} | provider={provider} | model={llm_model}")

    # 中转站/Cloudflare 常见 520/524/502/503 短暂失败。
    # 这里做轻量重试；若仍失败，由上层按批次降级/跳过，避免整条任务失败。
    transient_status = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 523, 524}
    last_error = None
    for attempt in range(1, 4):
        try:
            res = requests.post(final_llm_url, headers=headers, json=data, timeout=timeout)
            if res.status_code == 200:
                payload = res.json()
                content = _extract_text_from_llm_payload(payload)
                return _extract_json_from_text(content)

            msg = res.text[:800]
            last_error = (
                f"LLM 请求失败 HTTP {res.status_code}: {msg}\n"
                f"识别协议: {provider}\n实际请求接口: {final_llm_url}"
            )
            if res.status_code not in transient_status:
                break

            wait_s = 2 * attempt
            log(f"LLM 临时失败 HTTP {res.status_code}，第 {attempt}/3 次，等待 {wait_s}s 后重试")
            time.sleep(wait_s)
        except requests.exceptions.RequestException as e:
            last_error = (
                f"LLM 网络请求异常: {str(e)}\n"
                f"识别协议: {provider}\n实际请求接口: {final_llm_url}"
            )
            wait_s = 2 * attempt
            log(f"LLM 网络异常，第 {attempt}/3 次，等待 {wait_s}s 后重试: {e}")
            time.sleep(wait_s)
        except Exception as e:
            # JSON 解析或模型返回格式错误不一定是临时错误，直接交给上层处理。
            raise

    raise RuntimeError(last_error or "LLM 请求失败，未知错误")

def segment_text_from_asr(seg_start, seg_end, asr_segments):
    texts = []
    for item in asr_segments or []:
        try:
            s = float(item.get("start", 0))
            e = float(item.get("end", 0))
            overlap = max(0.0, min(seg_end, e) - max(seg_start, s))
            if overlap > 0.05:
                txt = str(item.get("text", "")).strip()
                if txt:
                    texts.append(txt)
        except Exception:
            continue
    return " ".join(texts).strip()


def segment_avg_db(audio_data, sample_rate, seg_start, seg_end):
    try:
        start = max(0, int(seg_start * sample_rate))
        end = min(len(audio_data), int(seg_end * sample_rate))
        if end <= start:
            return -120.0
        chunk = audio_data[start:end]
        if len(chunk) == 0:
            return -120.0
        rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
        return 20.0 * np.log10(rms + 1e-12)
    except Exception:
        return -120.0


def batch_items(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def safe_int_range(value, default, min_value, max_value):
    try:
        n = int(float(value))
    except Exception:
        n = int(default)
    return max(int(min_value), min(int(max_value), n))


def apply_llm_smart_clip(segments, asr_segments, audio_data, sample_rate, llm_url, llm_key, llm_model, llm_provider="自动识别", smart_mode="标准", llm_batch_size=8):
    """
    用对话大模型判断候选片段是否保留。
    这一版是“容错拆批版”：
    - 一个批次 502/520/524 失败时，不再让整个智能剪辑回退；
    - 自动拆成更小批次重试；
    - 单条仍失败时，保守保留该片段；
    - 请求体尽量短，只要求返回 id/keep/trim_left/trim_right，降低中转站压力。
    """
    if not segments:
        return segments, "🧠 智能剪辑：没有候选片段。"
    if not asr_segments:
        return segments, "🧠 智能剪辑已跳过：没有 ASR 文本，继续使用 VAD 片段。"

    candidates = []
    for idx, (s, e) in enumerate(segments, start=1):
        text = segment_text_from_asr(float(s), float(e), asr_segments)
        # 给 LLM 的文本限制长度，避免单个片段文本过长导致中转站 502/520。
        text = str(text or "").strip()
        if len(text) > 160:
            text = text[:160] + "…"
        candidates.append({
            "id": idx,
            "dur": round(float(e) - float(s), 2),
            "text": text,
            "db": round(segment_avg_db(audio_data, sample_rate, float(s), float(e)), 1)
        })

    system_prompt = (
        "你是一个短视频粗剪助手。根据片段文字判断是否保留。"
        "只返回 JSON 数组，不要 Markdown，不要解释。"
        "每项格式：{\"id\":1,\"keep\":true,\"trim_left\":0,\"trim_right\":0}。"
        "trim_left/trim_right 单位秒，范围 0 到 0.5。不要改 id。"
    )

    mode_rule = {
        "宽松": "宽松：只删除明显空白、纯噪声、咳嗽、无意义口头禅。",
        "标准": "标准：保留有效讲解、操作步骤、参数、结论；删除嗯啊这个那个、明显停顿和无信息片段。",
        "严格": "严格：只保留信息密度高的讲解和关键操作；删除寒暄、犹豫、重复、低价值铺垫。"
    }.get(smart_mode, "标准：保留有效讲解，删除无意义片段。")

    batch_size = safe_int_range(llm_batch_size, 8, 1, 30)
    log(f"智能剪辑 LLM 容错拆批：初始批次大小={batch_size}；候选片段={len(candidates)}")

    decisions = {}
    failed_single = 0
    failed_batches = 0
    retried_batches = 0

    def _normalize_decisions(parsed):
        if isinstance(parsed, dict):
            parsed = parsed.get("decisions") or parsed.get("items") or parsed.get("segments") or parsed.get("result") or []
        if not isinstance(parsed, list):
            return []
        out = []
        for d in parsed:
            if not isinstance(d, dict):
                continue
            try:
                sid = int(d.get("id"))
            except Exception:
                continue
            keep_raw = d.get("keep", True)
            if isinstance(keep_raw, str):
                keep = keep_raw.strip().lower() not in {"false", "0", "no", "drop", "delete", "删", "删除"}
            else:
                keep = bool(keep_raw)
            try:
                tl = max(0.0, min(0.5, float(d.get("trim_left", 0) or 0)))
                tr = max(0.0, min(0.5, float(d.get("trim_right", 0) or 0)))
            except Exception:
                tl, tr = 0.0, 0.0
            out.append({"id": sid, "keep": keep, "trim_left": tl, "trim_right": tr})
        return out

    def _call_clip_batch(batch, depth=0):
        """失败自动拆批。返回已写入 decisions 的数量。"""
        nonlocal failed_single, failed_batches, retried_batches
        compact = [{"id": x["id"], "dur": x["dur"], "text": x["text"], "db": x["db"]} for x in batch]
        user_payload = (
            f"规则：{mode_rule}\n"
            "判断要求：\n"
            "- 无文字、纯噪声、咳嗽、键盘声、长停顿：keep=false。\n"
            "- 只有嗯/啊/这个/那个/然后等口头禅且没有信息：keep=false。\n"
            "- 有操作步骤、参数、原因、结论、有效讲解：keep=true。\n"
            "- 不确定时 keep=true。\n"
            "- 只返回 JSON 数组，不要解释。\n"
            "候选：" + json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        )
        try:
            parsed = call_chat_llm_json(
                llm_url, llm_key, llm_model,
                system_prompt, user_payload,
                llm_provider=llm_provider,
                timeout=120
            )
            normalized = _normalize_decisions(parsed)
            for d in normalized:
                decisions[int(d["id"])] = d
            # 未返回的 id 保守保留，但不算失败；后面默认保留。
            return len(normalized)
        except Exception as e:
            failed_batches += 1
            log(f"智能剪辑 LLM 批次失败，batch={len(batch)} depth={depth}: {str(e)[:300]}")
            if len(batch) > 1:
                retried_batches += 1
                mid = max(1, len(batch) // 2)
                return _call_clip_batch(batch[:mid], depth + 1) + _call_clip_batch(batch[mid:], depth + 1)

            # 单条也失败：保守保留该片段，避免整个智能剪辑回退。
            failed_single += 1
            only = batch[0]
            decisions[int(only["id"])] = {"id": int(only["id"]), "keep": True, "trim_left": 0.0, "trim_right": 0.0}
            return 0

    for batch in batch_items(candidates, batch_size):
        _call_clip_batch(batch)

    if not decisions:
        return segments, "⚠️ 智能剪辑 LLM 没有返回任何有效决策，已继续使用 VAD 片段。"

    new_segments = []
    dropped = 0
    default_kept = 0
    for idx, (s, e) in enumerate(segments, start=1):
        d = decisions.get(idx)
        if not d:
            # 没返回决策时保守保留
            default_kept += 1
            new_segments.append([float(s), float(e)])
            continue
        keep = bool(d.get("keep", True))
        if not keep:
            dropped += 1
            continue
        try:
            tl = max(0.0, min(0.5, float(d.get("trim_left", 0) or 0)))
            tr = max(0.0, min(0.5, float(d.get("trim_right", 0) or 0)))
        except Exception:
            tl, tr = 0.0, 0.0
        ns = float(s) + tl
        ne = float(e) - tr
        if ne - ns >= 0.12:
            new_segments.append([ns, ne])
        else:
            dropped += 1

    if not new_segments:
        return segments, "⚠️ 智能剪辑把所有片段都删掉了，已自动回退使用原 VAD 片段。"

    # 再合并非常近的片段，减少碎片
    merged = []
    for s, e in new_segments:
        if not merged or s > merged[-1][1] + 0.12:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)

    before_sec = sum(e - s for s, e in segments)
    after_sec = sum(e - s for s, e in merged)
    extra = []
    if retried_batches:
        extra.append(f"自动拆批 {retried_batches} 次")
    if failed_single:
        extra.append(f"单条失败保留原片段 {failed_single} 条")
    if default_kept:
        extra.append(f"未返回决策保守保留 {default_kept} 条")
    extra_text = "；" + "；".join(extra) if extra else ""

    return merged, (
        f"🧠 智能剪辑完成：候选 {len(segments)} 段，删除 {dropped} 段，"
        f"保留 {len(merged)} 段；保留时长 {before_sec:.1f}s → {after_sec:.1f}s。"
        f"LLM 初始批次大小: {batch_size}{extra_text}。"
    )


def _strip_for_subtitle_compare(text):
    """用于判断 LLM 是否把字幕改偏：去掉空白和常见标点，只比较主体文字。"""
    import re
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。！？、；：,.!?;:'\"“”‘’（）()【】\[\]《》<>\-—…~·`|/\\]", "", text)
    return text.lower()


def _safe_subtitle_similarity(a, b):
    from difflib import SequenceMatcher
    aa = _strip_for_subtitle_compare(a)
    bb = _strip_for_subtitle_compare(b)
    if not aa and not bb:
        return 1.0
    if not aa or not bb:
        return 0.0
    return SequenceMatcher(None, aa, bb).ratio()


def _is_safe_polished_subtitle(original, polished, level="轻度"):
    """
    防止 LLM 把字幕改成另一段内容。
    只允许安全纠错/标点/少量术语修正；低相似度、过长、疑似 hallucination 直接丢弃。
    """
    orig = _clean_subtitle_text(original)
    new = _clean_subtitle_text(polished)
    if not new:
        return False, "空文本"
    if new == orig:
        return True, "未改动"

    orig_core = _strip_for_subtitle_compare(orig)
    new_core = _strip_for_subtitle_compare(new)
    if not orig_core:
        return False, "原文为空"

    # 长度限制：字幕优化不是重写脚本，不能大幅扩写。
    ratio = len(new_core) / max(1, len(orig_core))
    if level == "轻度":
        min_ratio, max_ratio, min_sim = 0.72, 1.22, 0.62
    elif level == "标准":
        min_ratio, max_ratio, min_sim = 0.65, 1.35, 0.55
    else:
        # 即便严格，也不能改成另一条字幕。
        min_ratio, max_ratio, min_sim = 0.58, 1.50, 0.48

    if ratio < min_ratio or ratio > max_ratio:
        return False, f"长度变化过大 ratio={ratio:.2f}"

    sim = _safe_subtitle_similarity(orig, new)
    if sim < min_sim:
        return False, f"相似度过低 sim={sim:.2f}"

    # 对很短的字幕更保守：短句一改就容易变成别的句子。
    if len(orig_core) <= 8 and sim < 0.75:
        return False, f"短字幕改动过大 sim={sim:.2f}"

    # 禁止 LLM 输出解释性文本或元信息。
    bad_markers = ["字幕", "音频", "视频中", "这句话", "原文", "修正", "注：", "备注", "无法判断"]
    if any(m in new for m in bad_markers) and not any(m in orig for m in bad_markers):
        return False, "疑似说明性/幻觉文本"

    return True, f"sim={sim:.2f}, ratio={ratio:.2f}"


def polish_srt_segments_with_llm(segments, llm_url, llm_key, llm_model, llm_provider="自动识别", polish_level="轻度", llm_batch_size=6):
    """
    安全字幕纠错：只改文字，不改时间轴，不新增/删除/合并/拆分字幕。

    这一版重点修复中转站 520/524：
    - 单个批次失败不会导致整份字幕纠错失败。
    - 失败批次会自动拆半重试，最小拆到 1 条。
    - 单条仍失败则保留原字幕，继续处理后续批次。
    - 整体任务仍然成功，只在日志里报告跳过了多少条。
    """
    if not segments:
        return segments, "🧠 字幕纠错：没有字幕片段。"

    if not llm_url or not llm_key or not llm_model:
        return segments, "⚠️ 字幕纠错跳过：对话大模型 API URL / Key / Model 未配置完整。"

    level = polish_level if polish_level in ["轻度", "标准", "严格"] else "轻度"
    level_rules = {
        "轻度": "只修正明显错别字、漏字、标点和专有名词；禁止改写句子；尽量保持原字数。",
        "标准": "修正错别字、标点、术语和轻微语病；禁止添加信息；不要重写表达。",
        "严格": "可以提高可读性，但必须忠于原句；禁止把字幕改成另一句话。"
    }
    system_prompt = (
        "你是字幕安全纠错器，不是文案改写助手。任务是逐条修正 ASR 字幕里的明显错别字和术语。"
        "字幕风格必须适合剪映口播短字幕：少标点，尽量不要逗号、顿号、分号、冒号、引号、省略号；一般不要加句号。"
        "绝对禁止根据上下文自由发挥，禁止补充原音频没有的信息，禁止把一句话改成另一句话。"
        "不能改变 id，不能改变顺序，不能新增、删除、合并或拆分字幕。"
        "每个输入 id 必须返回且只返回一个同 id 的 text。"
        "如果某条字幕你不确定怎么改，必须原样返回，最多只去掉多余标点。"
        f"当前优化程度：{level}。{level_rules[level]}"
        "只返回 JSON 数组，每项形如 {\"id\": 1, \"text\": \"...\"}。不要返回 Markdown。"
    )

    original = []
    for idx, s in enumerate(segments, start=1):
        original.append({
            "id": idx,
            "start": float(s.get("start", 0)),
            "end": float(s.get("end", 0)),
            "text": _clean_subtitle_text(s.get("text", ""))
        })

    batch_size = safe_int_range(llm_batch_size, 6, 1, 20)
    log(f"字幕纠错 LLM 批次大小: {batch_size}；字幕条数: {len(original)}")

    id_to_new = {}
    total_rejected = 0
    total_changed = 0
    skipped_due_to_llm_error = 0
    failed_batches = 0

    def _call_polish_batch(batch, depth=0):
        """返回 (updates, changed, rejected, skipped, failed_batches)。updates 中只含安全后的文本。"""
        nonlocal failed_batches
        compact_batch = [{"id": x["id"], "text": x["text"]} for x in batch]
        original_map = {int(x["id"]): x["text"] for x in batch}
        user_payload = (
            "逐条纠错下面的字幕。只能修错别字和术语；标点要尽量少，不要主动增加逗号句号。"
            "不能改写，不能扩写，不能补充信息。不确定就原样返回。必须返回 JSON 数组，数量和 id 必须与输入一致。\n"
            + json.dumps(compact_batch, ensure_ascii=False, separators=(",", ":"))
        )

        try:
            parsed = call_chat_llm_json(
                llm_url, llm_key, llm_model,
                system_prompt, user_payload,
                llm_provider=llm_provider,
                timeout=90
            )
        except Exception as e:
            # 批次失败时自动拆半，防止一个 520 让整份字幕纠错失败。
            log(f"字幕纠错批次失败，batch={len(batch)} depth={depth}: {str(e)[:300]}")
            if len(batch) > 1:
                mid = len(batch) // 2
                left = _call_polish_batch(batch[:mid], depth + 1)
                right = _call_polish_batch(batch[mid:], depth + 1)
                merged = {}
                merged.update(left[0])
                merged.update(right[0])
                return (
                    merged,
                    left[1] + right[1],
                    left[2] + right[2],
                    left[3] + right[3],
                    left[4] + right[4]
                )

            failed_batches += 1
            # 单条也失败：保留原文，不再影响后续字幕。
            only = batch[0]
            return ({int(only["id"]): only["text"]}, 0, 0, 1, 1)

        if isinstance(parsed, dict):
            parsed = parsed.get("items") or parsed.get("segments") or parsed.get("subtitles") or []
        if not isinstance(parsed, list):
            if len(batch) > 1:
                mid = len(batch) // 2
                left = _call_polish_batch(batch[:mid], depth + 1)
                right = _call_polish_batch(batch[mid:], depth + 1)
                merged = {}
                merged.update(left[0])
                merged.update(right[0])
                return (
                    merged,
                    left[1] + right[1],
                    left[2] + right[2],
                    left[3] + right[3],
                    left[4] + right[4]
                )
            only = batch[0]
            return ({int(only["id"]): only["text"]}, 0, 0, 1, 1)

        returned = {}
        for item in parsed:
            try:
                idx = int(item.get("id"))
                if idx not in original_map:
                    continue
                txt = _clean_subtitle_text(item.get("text", ""))
                returned[idx] = txt
            except Exception:
                continue

        updates = {}
        changed = 0
        rejected = 0
        skipped = 0

        # 丢失的 id 直接原文保留，不再整批失败。
        for idx, orig_txt in original_map.items():
            new_txt = returned.get(idx, orig_txt)
            ok, reason = _is_safe_polished_subtitle(orig_txt, new_txt, level)
            if ok:
                updates[idx] = new_txt
                if new_txt != orig_txt:
                    changed += 1
            else:
                updates[idx] = orig_txt
                rejected += 1

        # 如果本批太多内容被安全规则拒绝，整批回退原文，避免模型跑偏。
        if rejected > max(2, int(len(batch) * 0.50)):
            updates = {int(x["id"]): x["text"] for x in batch}
            changed = 0
            rejected = len(batch)

        return updates, changed, rejected, skipped, 0

    for batch in batch_items(original, batch_size):
        updates, changed, rejected, skipped, failed = _call_polish_batch(batch)
        id_to_new.update(updates)
        total_changed += changed
        total_rejected += rejected
        skipped_due_to_llm_error += skipped

    # 如果因为中转站失败跳过过多，也不要报失败；保留原字幕并明确说明。
    out = []
    for item in original:
        ns = dict(segments[item["id"] - 1])
        ns["text"] = id_to_new.get(item["id"], item["text"])
        out.append(ns)

    if skipped_due_to_llm_error >= len(original):
        return segments, (
            "⚠️ 字幕纠错全部跳过：对话大模型/中转站请求持续失败。"
            "已保留原始 ASR 字幕，不影响 SRT 时间轴。建议测试连通性或换更稳定通道。"
        )

    return out, (
        f"🧠 字幕安全纠错完成：优化程度 {level}，处理 {len(out)} 条，"
        f"修改 {total_changed} 条，拒绝不安全修改 {total_rejected} 条，"
        f"LLM 请求失败保留原文 {skipped_due_to_llm_error} 条。时间轴未改动。"
    )

# ================= 独立 SRT 生成函数 =================


def transcribe_plain_chunked_for_srt(input_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language, chunk_sec=8.0):
    """
    独立字幕专用：纯 ASR。

    修复点：
    - 不再做固定 8 秒切块；固定切块会在块边界漏字、漏句，并造成后续字幕漂移。
    - 优先整段音频交给 ASR，并请求 word-level timestamp；如果接口返回 words，就用真实词时间生成单行短字幕。
    - 如果接口不支持 words，则回退到 ASR 原始 segment。
    - 不使用 VAD，不做 AI 剪辑，不做时间轴重映射。
    """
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
        "🎯 字幕时间轴基准: 当前所选视频/音频文件",
        "✂️ 识别方式: 纯 ASR，不使用 VAD，不进行 AI 剪辑/重映射。",
        "🧭 时间轴策略: 优先使用 ASR word 时间戳生成短字幕；接口不支持 words 时回退原始 segment。",
        asr_log
    ]
    return segments, fallback_text, "\n".join([x for x in logs if x])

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
    独立字幕生成模块：
    - 只负责“当前文件 -> SRT”；
    - 不调用 AI 剪辑，不调用 VAD 切片，不生成 XML/MP4；
    - 可独立选择 ASR：自动 / 强制 API / 强制本地；
    - 可选对话大模型“安全纠错”，但不改变字幕时间轴。
    """
    log("========== generate_standalone_srt called ==========")
    log(f"selected_file={selected_file}")

    if not selected_file or "❌" in selected_file or "📂" in selected_file:
        return "请先选择文件", None

    base_name = os.path.splitext(selected_file)[0]
    input_path = os.path.join(SRT_DIR, selected_file)
    out_path = os.path.join(SRT_DIR, f"{base_name}.srt")

    try:
        # 独立字幕生成是纯 ASR，但使用短窗口识别，避免整条音频 ASR 返回超长字幕。
        # 不使用 VAD，不做 AI 剪辑，不做时间轴重映射。
        segments, fallback_text, asr_log = transcribe_plain_chunked_for_srt(
            input_path=input_path,
            api_url=standalone_api_url,
            api_key=standalone_api_key,
            api_model=standalone_api_model,
            asr_mode=standalone_asr_mode,
            local_model_name=standalone_local_model_name,
            local_language=standalone_local_language,
            chunk_sec=8.0
        )

        if segments:
            status_parts = [
                "✅ 独立字幕识别成功！",
                "🎯 字幕时间轴基准: 当前所选视频/音频文件",
                "✂️ 识别方式: 纯 ASR 短窗口识别，不使用 VAD，不进行 AI 剪辑/重映射。",
                asr_log
            ]

            # 时间轴优先：不按字符重新拆分字幕，避免越往后越偏。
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

# ================= AI 剪辑及附带字幕生成函数 =================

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

    if progress:
        progress(0.02, desc="AI 任务初始化")

    if not selected_file or "❌" in selected_file or "📂" in selected_file:
        return "请选择文件", None

    if not AI_READY:
        return f"❌ AI 引擎未成功加载，无法运行 AI 剪辑。\n错误: {AI_ERROR}", None

    if is_export and (not export_xml) and (not gen_srt) and (not export_mp4):
        return "❌ 请至少勾选一个导出内容：XML / SRT / MP4。", None

    input_path = os.path.join(NAS_INPUT_DIR, selected_file)
    tmp_wav = os.path.join(LOCAL_TMP_DIR, f"ai_vad_{os.getpid()}.wav")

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
            return (
                "❌ AI 音频提取失败。\n\n"
                f"执行命令:\n{' '.join(audio_cmd)}\n\n"
                f"STDERR:\n{audio_result.stderr}"
            ), None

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
        fps = 60 if fps_val > 45 else 30

        duration = get_video_duration(input_path)
        total_frames = int(duration * fps)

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
            return "⚠️ AI 没有检测到可保留语音片段，请降低 AI 严格度或者检查音频。", None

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
                    return "⚠️ 智能剪辑后没有可保留片段，请降低严格度或关闭智能剪辑。", None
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

            return html, None

        os.makedirs(NAS_OUTPUT_DIR, exist_ok=True)
        ai_output_dir = get_ai_export_dir(selected_file)

        out_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT.xml"
        out_path = os.path.join(ai_output_dir, out_name)

        mac_path = input_path.replace("/mnt/nas_videos", "/Volumes/videos")
        mac_path = f"file://localhost{mac_path}"

        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<xmeml version="4">
  <sequence>
    <name>🎬[AI已粗剪]_{selected_file}</name>
    <duration>{total_frames}</duration>
    <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
    <media>
      <video>
        <format>
          <samplecharacteristics>
            <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
            <width>{int(export_width)}</width><height>{int(export_height)}</height>
            <pixelaspectratio>square</pixelaspectratio>
          </samplecharacteristics>
        </format>
        <track>"""

        c_out = 0
        v_clips = ""
        a_clips = ""
        export_segments = []  # 与 XML 帧边界一致的片段；后续 SRT 和 MP4 都使用它，保证三者对应。

        for i, (s, e) in enumerate(segments):
            s_f = int(s * fps)
            e_f = int(e * fps)
            dur_f = e_f - s_f

            if dur_f <= 0:
                continue

            export_segments.append((s_f / fps, e_f / fps))

            if i == 0:
                file_tag = f"""
                <file id="file-1">
                  <name>{selected_file}</name>
                  <pathurl>{mac_path}</pathurl>
                  <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
                  <duration>{total_frames}</duration>
                  <media>
                    <video>
                      <samplecharacteristics>
                        <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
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
                <name>{selected_file}</name>
                <enabled>TRUE</enabled><duration>{total_frames}</duration>
                <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
                <start>{c_out}</start><end>{c_out + dur_f}</end><in>{s_f}</in><out>{e_f}</out>
                {file_tag}
              </clipitem>"""

            a_clips += f"""
              <clipitem id="aclip-{i}">
                <name>{selected_file}</name>
                <enabled>TRUE</enabled><duration>{total_frames}</duration>
                <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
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

        if progress:
            progress(0.75, desc="写入 AI 输出文件")

        segments_for_output = export_segments if export_segments else segments
        generated_paths = []

        if export_xml:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(xml)
            generated_paths.append(out_path)
            status_msg = (
                f"✅ AI XML 生成成功！\n"
                f"🎯 XML 已存入 NAS:\n{out_path}\n"
                f"{res_msg}\n"
                f"🎯 Mac 路径已映射为: /Volumes/videos/input"
            )
        else:
            status_msg = (
                f"✅ AI 剪辑片段分析完成。\n"
                f"ℹ️ 本次未勾选 XML，所以不会写入 XML 文件。\n"
                f"{res_msg}\n"
                f"🎯 Mac 路径仍按 /Volumes/videos/input 映射。"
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

                    status_msg += f"\n\n📝 完美对齐的 SRT 字幕已生成: {srt_out_name}"

                elif fallback_text:
                    txt_out_name = f"{os.path.splitext(selected_file)[0]}_AI_EXPORT.txt"
                    txt_out_path = os.path.join(ai_output_dir, txt_out_name)

                    with open(txt_out_path, "w", encoding="utf-8") as tf_out:
                        tf_out.write(fallback_text)
                    generated_paths.append(txt_out_path)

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

        return status_msg, bundle_path or (generated_paths[-1] if generated_paths else None)

    except Exception as e:
        return f"❌ AI 导出失败: {str(e)}", None

    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


# ================= 基础版本代码 =================

def get_video_list():
    if not os.path.exists(NAS_INPUT_DIR):
        return ["❌ NAS Input 路径不存在"]

    files = [
        f for f in os.listdir(NAS_INPUT_DIR)
        if f.lower().endswith((".mp4", ".mov", ".mkv"))
    ]

    if not files:
        return ["📂 input 目录为空"]

    files.sort(key=lambda x: os.path.getmtime(os.path.join(NAS_INPUT_DIR, x)), reverse=True)
    return files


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



# ================= 导出进度与视频渲染辅助 =================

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


def ffmpeg_has_encoder(name):
    return name in get_ffmpeg_encoders_text()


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


def _ffmpeg_between_expr(segments):
    """
    生成 FFmpeg select/aselect 表达式。
    注意 between() 里的逗号需要转义，否则 FFmpeg filter parser 会把它当作参数分隔符。
    """
    parts = []
    for start, end in segments:
        start = max(0.0, float(start))
        end = max(start + 0.001, float(end))
        parts.append(f"between(t\\,{start:.4f}\\,{end:.4f})")
    return "+".join(parts) if parts else "0"



# ================= 精确低内存 MP4 渲染：按小批次 trim/atrim，再拼接 chunk =================
# 说明：
# - 直接用 ffconcat inpoint/outpoint 会因为 H264 关键帧预滚导致音画错位。
# - 单次 147 段 trim/concat 会占用大量内存并触发 OOM。
# - 这里把 AI 片段分成小批次，每批用 trim/atrim 精确裁切并渲染成临时 chunk，最后 concat copy 成最终 MP4。
# - 大视频临时 chunk 写在 NAS 输出目录的隐藏文件夹，不写本地 SSD；本地只写很小的 filter/list 文本。

CHUNK_SEGMENT_COUNT = 1
KEEP_FAILED_CHUNKS = False

def _segment_batches(segments, batch_size=CHUNK_SEGMENT_COUNT):
    clean = []
    for s, e in segments:
        try:
            s = float(s)
            e = float(e)
            if e - s > 0.02:
                clean.append((s, e))
        except Exception:
            continue
    for i in range(0, len(clean), batch_size):
        yield clean[i:i + batch_size]


def build_precise_chunk_filter(input_path, chunk_segments, width, height, bg_color, video_codec):
    """
    为一个小批次片段构建精确裁切 filter。
    每段视频和音频使用同一组 start/end：
      trim + setpts
      atrim + asetpts
    再 concat。这样音频、视频、SRT 使用完全同一份时间段。
    """
    width = int(width)
    height = int(height)
    if width % 2:
        width += 1
    if height % 2:
        height += 1

    color = ffmpeg_color_value(bg_color)
    audio = has_audio_stream(input_path)
    is_vaapi = video_codec in ["h264_vaapi", "hevc_vaapi"]
    out_format = "nv12" if is_vaapi else "yuv420p"

    lines = []
    concat_inputs = []

    for i, (s, e) in enumerate(chunk_segments):
        # 避免小数过长导致 filter 表达式可读性差
        s_txt = f"{float(s):.6f}"
        e_txt = f"{float(e):.6f}"
        lines.append(
            f"[0:v]trim=start={s_txt}:end={e_txt},"
            f"setpts=PTS-STARTPTS[v{i}]"
        )
        if audio:
            lines.append(
                f"[0:a]atrim=start={s_txt}:end={e_txt},"
                f"asetpts=PTS-STARTPTS[a{i}]"
            )
            concat_inputs.append(f"[v{i}][a{i}]")
        else:
            concat_inputs.append(f"[v{i}]")

    if audio:
        lines.append(
            "".join(concat_inputs) +
            f"concat=n={len(chunk_segments)}:v=1:a=1[vcat][outa]"
        )
    else:
        lines.append(
            "".join(concat_inputs) +
            f"concat=n={len(chunk_segments)}:v=1:a=0[vcat]"
        )

    video_chain = (
        f"[vcat]scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={color},"
        f"setsar=1,format={out_format}"
    )
    if is_vaapi:
        lines.append(video_chain + ",hwupload[outv]")
    else:
        lines.append(video_chain + "[outv]")

    return ";\n".join(lines), audio, width, height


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
    MERGE_GAP_SEC = 0.18
    for s, e in clean_segments:
        if not merged or s > merged[-1][1] + MERGE_GAP_SEC:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    clean_segments = [(float(s), float(e)) for s, e in merged]

    try:
        if os.path.exists(output_path):
            os.remove(output_path)
    except Exception:
        pass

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
        # 这里改为先保留 concat demuxer 选中片段的真实 PTS，再用 fps=60 做最终显示帧率，
        # 音频也保留 PTS 并用 aresample async 拉齐，优先保证音画同步。
        video_chain = (
            "[0:v]select=concatdec_select,"
            "setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={color},"
            "setsar=1,"
            "fps=60,"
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
            output_path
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

        if not os.path.exists(output_path) or os.path.getsize(output_path) < 1024:
            return (
                98,
                out_text[-12000:],
                (err_text + f"\nFFmpeg 返回成功，但输出文件不存在或过小: {output_path}")[-12000:],
                elapsed,
                " ".join(cmd)
            )

        if progress:
            progress(1.0, desc="MP4 渲染完成")

        return (
            0,
            out_text[-12000:] + f"\nMP4 已直接写入 NAS: {output_path}\n渲染方式: concat demuxer + concatdec_select 同步修复版；视频按真实 PTS 对齐后转 60fps，音频 aresample async 拉齐。",
            err_text[-12000:],
            elapsed,
            " ".join(cmd)
        )

    finally:
        for fp in [concat_path, filter_path]:
            try:
                if os.path.exists(fp):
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


def run_ai_export_for_ui(v, ml, mr, vt, w, h, ar, gx, gs, gm, gz, au, ak, am, mode, lm, lang, bg, vc, ac, smart_clip, smart_mode, polish_srt, llm_url, llm_key, llm_model, llm_provider, srt_polish_level, llm_clip_batch_size, llm_srt_batch_size):
    """
    同步版本，保留给调试使用。正式按钮使用后台版本，避免网页切换后进度丢失/任务中断。
    """
    status, path = run_ai_analysis(
        v, ml, mr, vt,
        True,
        w, h, ar,
        gs,
        au, ak, am,
        mode, lm, lang,
        bg, vc, ac,
        gm,
        gx,
        gz,
        smart_clip,
        smart_mode,
        polish_srt,
        llm_url,
        llm_key,
        llm_model,
        llm_provider,
        srt_polish_level,
        llm_clip_batch_size,
        llm_srt_batch_size
    )

    if path:
        detail = (
            "AI 导出已按勾选项完成；所有勾选输出都使用同一份 AI 剪辑片段。\n"
            f"当前下载文件: {path}\n\n"
            f"{status}"
        )
        return status, path, make_progress_html(100, "AI 勾选项导出完成", detail)

    detail = (
        "AI 导出失败或未生成文件。\n\n"
        f"{status}"
    )
    return status, None, make_progress_html(100, "AI 导出失败", detail)


def job_state_to_outputs(state=None, empty_updates=False):
    """把持久化任务状态转换成 Gradio 输出。"""
    global CURRENT_WORKER
    state = state or load_job_state()
    if not state:
        if empty_updates:
            return gr.update(), gr.update(), gr.update()
        return (
            "当前没有后台导出任务。",
            None,
            make_progress_html(0, "后台任务", "当前没有后台导出任务。")
        )

    # 如果状态文件还写着 running，但当前 Python 进程里后台线程已经没了，
    # 说明任务异常退出或服务重启过，不能让页面永远卡在 89% / running。
    if state.get("status") == "running" and (CURRENT_WORKER is None or not CURRENT_WORKER.is_alive()):
        state["status"] = "error"
        state["title"] = "后台任务已停止"
        state["detail"] = (
            "状态文件仍显示 running，但当前服务进程里没有活跃后台线程。\n"
            "这通常表示任务在 FFmpeg 收尾、复制 NAS、浏览器断开或服务重启时中断。\n"
            "请检查 /mnt/nas_videos/output 里是否已有完整输出。"
        )
        state["result_text"] = state["detail"]
        save_job_state(state)

    percent = int(state.get("percent", 0))
    title = state.get("title") or "后台任务"
    detail = state.get("detail") or ""
    status = state.get("status") or "unknown"
    result_text = state.get("result_text") or ""
    file_path = state.get("file_path")

    header = (
        f"任务状态: {status}\n"
        f"任务ID: {state.get('job_id', '')}\n"
        f"开始时间: {state.get('started_at', '')}\n"
        f"更新时间: {state.get('updated_at', '')}\n"
        f"进度: {percent}%\n\n"
    )

    text = header + (result_text if result_text else detail)
    html = make_progress_html(percent, title, text)

    # 运行中不要清空下载区；完成后才返回文件。
    if status == "running":
        return text, gr.update(), html

    if file_path and os.path.exists(file_path):
        return text, file_path, html

    return text, gr.update(), html


def refresh_background_job_status():
    # 手动刷新：完成后会把文件放到下载区。
    return job_state_to_outputs(empty_updates=True)


def refresh_background_job_status_light():
    # 自动轮询：只更新文字和进度条，不反复把 ZIP/MP4 文件塞进 File 组件。
    # 否则大文件每几秒被前端处理一次，页面很容易一直转圈/卡死。
    state = load_job_state()
    if not state:
        return gr.update(), gr.update(), gr.update()

    text, _file_value, html = job_state_to_outputs(state)
    return text, gr.update(), html


def start_ai_export_background(v, ml, mr, vt, w, h, ar, gx, gs, gm, gz, au, ak, am, mode, lm, lang, bg, vc, ac, smart_clip, smart_mode, polish_srt, llm_url, llm_key, llm_model, llm_provider, srt_polish_level, llm_clip_batch_size, llm_srt_batch_size):
    """
    后台启动按勾选项执行的 AI 导出。
    浏览器切换/刷新不会影响任务；进度写入本地 /opt/auto-editor-web/runtime/autoeditor_current_job.json。
    """
    global CURRENT_WORKER

    if not v or "❌" in v or "📂" in v:
        return (
            "❌ 请先选择一个有效视频文件。",
            gr.update(),
            make_progress_html(0, "未开始", "请选择有效视频文件。")
        )

    if (not gx) and (not gs) and (not gm):
        return (
            "❌ 请至少勾选一个输出内容：XML / SRT / MP4。ZIP 只是打包选项，不能单独作为输出。",
            gr.update(),
            make_progress_html(0, "未开始", "请至少勾选 XML / SRT / MP4 其中一个。")
        )

    existing = load_job_state()
    if existing and existing.get("status") == "running":
        # 如果是当前进程里仍然活着的后台线程，就继续显示它；
        # 如果是服务重启/网页刷新后遗留的 running 状态，不能永远卡住新任务。
        if CURRENT_WORKER is not None and CURRENT_WORKER.is_alive():
            return job_state_to_outputs(existing)

        existing["status"] = "error"
        existing["title"] = "上一次后台任务已中断"
        existing["detail"] = (
            "检测到状态文件里还有 running 任务，但当前服务进程里没有对应的后台线程。\n"
            "这通常是服务重启、浏览器断开、或上一次任务异常退出后遗留的状态。\n"
            "现在会允许启动新的导出任务。"
        )
        existing["result_text"] = existing["detail"]
        save_job_state(existing)

    job_id = uuid.uuid4().hex[:12]
    base_name = os.path.splitext(v)[0]
    selected_outputs = []
    if gx:
        selected_outputs.append("XML")
    if gs:
        selected_outputs.append("SRT")
    if gm:
        selected_outputs.append("MP4")
    if gz:
        selected_outputs.append("ZIP打包")
    selected_text = " / ".join(selected_outputs)

    initial_state = {
        "job_id": job_id,
        "kind": "ai_bundle",
        "status": "running",
        "percent": 1,
        "title": "AI 导出任务已启动",
        "detail": f"正在后台按勾选项导出：{selected_text}。\n如果同时勾选 SRT + MP4，会先生成 MP4，再从最终 MP4 音频重新识别 SRT。\n切换网页或刷新后，手动点“刷新/恢复后台任务进度”即可从本地状态文件恢复。",
        "file_path": None,
        "result_text": "",
        "selected_file": v,
        "started_at": now_text(),
        "updated_at": now_text()
    }
    save_job_state(initial_state)

    def worker():
        progress = PersistentProgress(job_id)
        try:
            log(f"========== background AI export started job_id={job_id} ==========")
            update_job_state(job_id, percent=2, title="后台 AI 导出运行中", detail="任务已进入后台线程。", status="running")
            status, path = run_ai_analysis(
                v, ml, mr, vt,
                True,
                w, h, ar,
                gs,
                au, ak, am,
                mode, lm, lang,
                bg, vc, ac,
                gm,
                gx,
                gz,
                smart_clip,
                smart_mode,
                polish_srt,
                llm_url,
                llm_key,
                llm_model,
                llm_provider,
                srt_polish_level,
                llm_clip_batch_size,
                llm_srt_batch_size,
                progress=progress
            )

            status_text_for_check = str(status)
            xml_ok = (not gx) or ("✅ AI XML 生成成功" in status_text_for_check)
            mp4_ok = (not gm) or ("✅ AI 对应 MP4 已生成" in status_text_for_check)
            srt_ok = (not gs) or (
                "📝 完美对齐的 SRT 字幕已生成" in status_text_for_check
                or "识别成功但没有时间轴" in status_text_for_check
            )

            # SRT 失败通常是 API/本地 ASR 网络或模型问题；只要 XML/MP4 已按勾选项成功，
            # 不把整个任务标成 error，而是标成“完成但有警告”。
            failed = (not xml_ok) or (not mp4_ok) or ((not gx) and (not gm) and (not srt_ok))
            warning = (gs and not srt_ok and not failed)

            update_job_state(
                job_id,
                percent=100,
                title="AI 导出失败" if failed else ("AI 导出完成（字幕有警告）" if warning else "AI 勾选项导出完成"),
                detail=status,
                status="error" if failed else "done",
                file_path=path if path and os.path.exists(path) else None,
                result_text=status
            )
            log(f"========== background AI export finished job_id={job_id} failed={failed} path={path} ==========")
        except Exception as e:
            err = f"❌ 后台 AI 导出异常: {str(e)}"
            log(err)
            update_job_state(
                job_id,
                percent=100,
                title="AI 导出异常",
                detail=err,
                status="error",
                file_path=None,
                result_text=err
            )

    CURRENT_WORKER = threading.Thread(target=worker, daemon=True)
    CURRENT_WORKER.start()
    return job_state_to_outputs(initial_state)




def start_regenerate_srt_background(v, au, ak, am, mode, lm, lang, polish_srt_enabled, llm_url, llm_key, llm_model, llm_provider, polish_existing_only, srt_polish_level, llm_srt_batch_size):
    """后台只重新生成/润色 SRT，不重新跑 VAD、智能剪辑或 MP4 渲染。"""
    global CURRENT_WORKER

    if not v or "❌" in v or "📂" in v:
        return (
            "❌ 请先选择一个有效视频文件。",
            gr.update(),
            make_progress_html(0, "未开始", "请选择有效视频文件。")
        )

    existing = load_job_state()
    if existing and existing.get("status") == "running":
        if CURRENT_WORKER is not None and CURRENT_WORKER.is_alive():
            return job_state_to_outputs(existing)
        existing["status"] = "error"
        existing["title"] = "上一次后台任务已中断"
        existing["detail"] = "检测到遗留 running 状态，但当前服务进程里没有后台线程；允许启动新的 SRT 任务。"
        existing["result_text"] = existing["detail"]
        save_job_state(existing)

    job_id = uuid.uuid4().hex[:12]
    base_name = os.path.splitext(v)[0]
    mp4_path = get_ai_export_path(base_name, "mp4", prefer_existing=True)
    srt_path = get_ai_export_path(base_name, "srt", prefer_existing=True)

    mode_text = "只润色已有 SRT" if polish_existing_only else "读取已导出 MP4 重新识别 SRT"
    initial_state = {
        "job_id": job_id,
        "kind": "regen_srt",
        "status": "running",
        "percent": 1,
        "title": "SRT 后台任务已启动",
        "detail": (
            f"模式: {mode_text}\n"
            f"目标 SRT: {srt_path}\n"
            f"已导出 MP4: {mp4_path}\n"
            "这个任务不会重新跑 VAD、智能剪辑或 MP4 渲染。"
        ),
        "file_path": None,
        "result_text": "",
        "selected_file": v,
        "started_at": now_text(),
        "updated_at": now_text()
    }
    save_job_state(initial_state)

    def worker():
        progress = PersistentProgress(job_id)
        try:
            log(f"========== background SRT regenerate started job_id={job_id} ==========")
            update_job_state(job_id, percent=2, title="后台 SRT 任务运行中", detail="正在复用已有导出文件。", status="running")
            status, path = regenerate_srt_from_existing_export(
                selected_file=v,
                api_url=au,
                api_key=ak,
                api_model=am,
                asr_mode=mode,
                local_model_name=lm,
                local_language=lang,
                polish_srt_enabled=polish_srt_enabled,
                llm_url=llm_url,
                llm_key=llm_key,
                llm_model=llm_model,
                llm_provider=llm_provider,
                polish_existing_only=polish_existing_only,
                srt_polish_level=srt_polish_level,
                llm_srt_batch_size=llm_srt_batch_size,
                progress=progress
            )
            failed = str(status).lstrip().startswith("❌")
            update_job_state(
                job_id,
                percent=100,
                title="SRT 任务失败" if failed else "SRT 任务完成",
                detail=status,
                status="error" if failed else "done",
                file_path=path if path and os.path.exists(path) else None,
                result_text=status
            )
            log(f"========== background SRT regenerate finished job_id={job_id} failed={failed} path={path} ==========")
        except Exception as e:
            err = f"❌ 后台 SRT 任务异常: {str(e)}"
            log(err)
            update_job_state(job_id, percent=100, title="SRT 任务异常", detail=err, status="error", file_path=None, result_text=err)

    CURRENT_WORKER = threading.Thread(target=worker, daemon=True)
    CURRENT_WORKER.start()
    return job_state_to_outputs(initial_state)



# ================= YouTube 简介 / 章节生成 =================

def list_youtube_srt_files(root_dir=None):
    """列出可用于生成 YouTube 简介的 SRT 文件，按修改时间倒序。
    默认优先扫描成品视频目录；也可在 UI 中填写任意目录，例如 /mnt/nas_videos/成品视频/第16期。
    """
    roots = []
    if root_dir:
        root_dir = os.path.expanduser(str(root_dir).strip())
        if root_dir:
            roots.append(root_dir)
    if not roots:
        roots = [FINISHED_VIDEO_ROOT, NAS_OUTPUT_DIR, SRT_DIR]

    files = []
    seen = set()
    video_exts = ('.mp4', '.mov', '.mkv', '.m4v')
    for root in roots:
        if not root or not os.path.exists(root):
            continue
        if os.path.isfile(root) and root.lower().endswith('.srt'):
            try:
                files.append((os.path.getmtime(root), root))
            except Exception:
                files.append((0, root))
            continue
        for dirpath, dirs, filenames in os.walk(root):
            # 跳过隐藏临时目录，避免 .autoeditor_chunks / .smbdelete 等干扰
            dirs[:] = [d for d in dirs if not d.startswith('.autoeditor_chunks_') and not d.startswith('.')]
            base_dir = os.path.basename(dirpath)
            if base_dir.startswith('.autoeditor_chunks_') or base_dir.startswith('.'):
                continue
            for name in filenames:
                if not name.lower().endswith('.srt'):
                    continue
                full = os.path.join(dirpath, name)
                if full in seen:
                    continue
                seen.add(full)
                try:
                    mtime = os.path.getmtime(full)
                except Exception:
                    mtime = 0
                # 优先显示同目录存在 mov/mp4 的 SRT；但没有视频也保留，便于单独分析字幕。
                stem = os.path.splitext(name)[0]
                has_video = any(os.path.exists(os.path.join(dirpath, stem + ext)) for ext in video_exts)
                files.append((mtime + (1 if has_video else 0), full))
    files.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in files]


def find_sibling_video_for_srt(srt_path):
    """在 SRT 同目录寻找同名视频，仅用于日志提示；生成简介主要依赖 SRT。"""
    if not srt_path:
        return None
    folder = os.path.dirname(srt_path)
    stem = os.path.splitext(os.path.basename(srt_path))[0]
    candidates = []
    # 兼容 xxx_AI_EXPORT.srt 与原视频名、成品视频名不完全一致的情况。
    stems = [stem]
    if stem.endswith('_AI_EXPORT'):
        stems.append(stem[:-10])
    exts = ['.mov', '.mp4', '.mkv', '.m4v']
    for st in stems:
        for ext in exts:
            p = os.path.join(folder, st + ext)
            if os.path.exists(p):
                return p
    # 找不到同名时，退而求其次取同目录最新视频。
    try:
        for name in os.listdir(folder):
            if name.lower().endswith(tuple(exts)):
                full = os.path.join(folder, name)
                candidates.append((os.path.getmtime(full), full))
    except Exception:
        pass
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    return None


def parse_srt_timestamp(ts):
    ts = str(ts).strip().replace(',', '.')
    parts = ts.split(':')
    try:
        if len(parts) == 3:
            h = int(parts[0]); m = int(parts[1]); sec = float(parts[2])
            return h * 3600 + m * 60 + sec
        if len(parts) == 2:
            m = int(parts[0]); sec = float(parts[1])
            return m * 60 + sec
    except Exception:
        pass
    return 0.0


def format_youtube_time(seconds):
    seconds = max(0, int(float(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def parse_srt_entries(srt_path):
    """解析 SRT 为 [{start,end,text}]。兼容编号缺失/空行不标准的文件。"""
    with open(srt_path, 'r', encoding='utf-8-sig', errors='ignore') as f:
        text = f.read()
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    blocks = re.split(r'\n\s*\n+', text.strip())
    entries = []
    for block in blocks:
        lines = [x.strip() for x in block.split('\n') if x.strip()]
        if not lines:
            continue
        time_idx = None
        for i, line in enumerate(lines):
            if '-->' in line:
                time_idx = i
                break
        if time_idx is None:
            continue
        try:
            left, right = lines[time_idx].split('-->', 1)
            start = parse_srt_timestamp(left.strip())
            end = parse_srt_timestamp(right.strip().split()[0])
        except Exception:
            continue
        caption_lines = lines[time_idx + 1:]
        caption = ' '.join(caption_lines)
        caption = re.sub(r'<[^>]+>', '', caption)
        caption = _clean_subtitle_text(caption) if '_clean_subtitle_text' in globals() else caption.strip()
        caption = re.sub(r'\s+', ' ', caption).strip()
        if caption and end > start:
            entries.append({'start': start, 'end': end, 'text': caption})
    entries.sort(key=lambda x: (x['start'], x['end']))
    return entries


def build_transcript_windows(entries, window_sec=45.0, max_window_chars=260):
    """把字幕压缩成按时间窗聚合的 transcript，便于 LLM 生成章节。"""
    if not entries:
        return []
    windows = []
    current_start = float(entries[0]['start'])
    current_end = current_start + float(window_sec)
    texts = []
    for e in entries:
        s0 = float(e.get('start', 0))
        txt = str(e.get('text', '')).strip()
        if not txt:
            continue
        if s0 >= current_end and texts:
            joined = re.sub(r'\s+', ' ', ' '.join(texts)).strip()
            if len(joined) > max_window_chars:
                joined = joined[:max_window_chars] + '…'
            windows.append({'start': current_start, 'end': current_end, 'text': joined})
            while s0 >= current_end:
                current_start = current_end
                current_end = current_start + float(window_sec)
            texts = []
        texts.append(txt)
    if texts:
        joined = re.sub(r'\s+', ' ', ' '.join(texts)).strip()
        if len(joined) > max_window_chars:
            joined = joined[:max_window_chars] + '…'
        windows.append({'start': current_start, 'end': current_end, 'text': joined})
    return windows


def format_windows_for_prompt(windows):
    lines = []
    for w in windows:
        lines.append(f"[{format_youtube_time(w['start'])}] {w['text']}")
    return '\n'.join(lines)


def split_windows_by_chars(windows, max_chars=9000):
    chunks = []
    cur = []
    cur_len = 0
    for w in windows:
        line_len = len(w.get('text', '')) + 20
        if cur and cur_len + line_len > max_chars:
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append(w)
        cur_len += line_len
    if cur:
        chunks.append(cur)
    return chunks


def safe_chapter_list(chapters, max_chapters=12):
    out = []
    seen_times = set()
    for ch in chapters or []:
        if not isinstance(ch, dict):
            continue
        time_text = str(ch.get('time', '')).strip()
        title = str(ch.get('title', '')).strip()
        if not title:
            continue
        # 兼容模型返回 seconds
        if not time_text and 'seconds' in ch:
            time_text = format_youtube_time(ch.get('seconds', 0))
        if not re.match(r'^(\d+:)?\d{1,2}:\d{2}$', time_text):
            # 不合规就跳过，后面会兜底
            continue
        if time_text in seen_times:
            continue
        seen_times.add(time_text)
        title = re.sub(r'^[\-–—\s]+', '', title)
        title = title[:42]
        out.append({'time': time_text, 'title': title})
        if len(out) >= int(max_chapters):
            break
    if out:
        # YouTube 章节要求第一章从 00:00 开始；如果不是，补一条。
        if out[0]['time'] not in ('0:00', '00:00'):
            out.insert(0, {'time': '00:00', 'title': '开场介绍'})
    return out[:int(max_chapters)]


def fallback_chapters_from_windows(windows, max_chapters=12):
    if not windows:
        return []
    total = len(windows)
    step = max(1, total // max(3, int(max_chapters)))
    chapters = []
    for i, w in enumerate(windows[::step]):
        text = re.sub(r'[，,。.!！?？、；;：:\"“”‘’（）()【】\[\]]+', ' ', w.get('text', '')).strip()
        title = text[:28] if text else '内容片段'
        chapters.append({'time': format_youtube_time(w['start']), 'title': title})
        if len(chapters) >= int(max_chapters):
            break
    if chapters and chapters[0]['time'] not in ('0:00', '00:00'):
        chapters.insert(0, {'time': '00:00', 'title': '开场介绍'})
    return chapters[:int(max_chapters)]


def build_youtube_description_markdown(result, srt_path, chapters, include_tags=True):
    title = str(result.get('title', '') or '').strip() or os.path.splitext(os.path.basename(srt_path))[0]
    intro = str(result.get('intro', '') or '').strip()
    description = str(result.get('description', '') or '').strip()
    tags = result.get('tags', []) or []
    if not isinstance(tags, list):
        tags = []
    pinned = str(result.get('pinned_comment', '') or '').strip()

    lines = []
    lines.append('# YouTube 视频简介')
    lines.append('')
    lines.append('## 标题建议')
    lines.append(title)
    lines.append('')
    lines.append('## 简介')
    if intro:
        lines.append(intro)
        lines.append('')
    lines.append(description or intro or '本视频根据字幕内容自动生成简介。')
    lines.append('')
    lines.append('## 章节索引')
    for ch in chapters:
        lines.append(f"{ch['time']} {ch['title']}")
    if include_tags and tags:
        lines.append('')
        lines.append('## 标签 / 关键词')
        # YouTube 标签不一定用 #，这里同时给普通关键词和 hashtags。
        clean_tags = [str(t).strip().replace('#', '') for t in tags if str(t).strip()]
        lines.append(', '.join(clean_tags[:18]))
        lines.append('')
        lines.append('## Hashtags')
        lines.append(' '.join('#' + re.sub(r'\s+', '', t) for t in clean_tags[:8] if t))
    if pinned:
        lines.append('')
        lines.append('## 置顶评论建议')
        lines.append(pinned)
    lines.append('')
    lines.append(f'---\n来源 SRT：`{srt_path}`')
    return '\n'.join(lines)


def generate_youtube_metadata_from_srt(
    srt_path,
    video_title_hint,
    description_style,
    max_chapters,
    include_tags,
    yt_llm_url,
    yt_llm_key,
    yt_llm_model,
    yt_llm_provider
):
    """根据 SRT 调用对话大模型生成 YouTube 简介与章节。"""
    if not srt_path or not os.path.exists(srt_path):
        return "❌ 请先选择一个已生成的 SRT 文件。", None, ""
    if not yt_llm_url or not yt_llm_key or not yt_llm_model:
        return "❌ 请填写对话大模型 API 地址 / Key / 模型名。", None, ""
    try:
        max_chapters = int(float(max_chapters or 12))
        max_chapters = max(3, min(max_chapters, 30))
    except Exception:
        max_chapters = 12

    try:
        entries = parse_srt_entries(srt_path)
        if not entries:
            return "❌ 没有从 SRT 解析到有效字幕。", None, ""

        windows = build_transcript_windows(entries, window_sec=45.0, max_window_chars=260)
        chunks = split_windows_by_chars(windows, max_chars=9000)
        title_hint = (video_title_hint or '').strip() or os.path.splitext(os.path.basename(srt_path))[0]
        style = (description_style or '标准').strip()

        provider, final_url = resolve_llm_endpoint(yt_llm_url, yt_llm_model, yt_llm_provider)
        logs = [
            f"🎯 已读取 SRT: {srt_path}",
            f"字幕条数: {len(entries)}；聚合时间窗: {len(windows)}；分析分块: {len(chunks)}",
            f"识别协议: {provider}",
            f"实际请求接口: {final_url}",
        ]

        sibling_video = find_sibling_video_for_srt(srt_path)
        if sibling_video:
            logs.append(f"🎬 已匹配同目录视频: {sibling_video}")
        else:
            logs.append("ℹ️ 未找到同目录同名视频，将只根据 SRT 文本生成简介/章节。")

        # 长视频先按块摘要，避免一次请求过长导致中转站 520/524。
        section_summaries = []
        if len(chunks) > 1:
            sys_prompt = (
                "你是视频内容分析助手。你会收到一段带时间戳的视频字幕摘要。"
                "请只根据字幕内容提炼这一段视频讲了什么，不要编造。"
                "必须返回 JSON，格式为 {\"sections\":[{\"time\":\"MM:SS\",\"title\":\"...\",\"summary\":\"...\"}],\"keywords\":[\"...\"]}。"
            )
            for idx, chunk in enumerate(chunks, start=1):
                payload = json.dumps({
                    "video_title_hint": title_hint,
                    "part": f"{idx}/{len(chunks)}",
                    "transcript_windows": format_windows_for_prompt(chunk)
                }, ensure_ascii=False)
                try:
                    obj = call_chat_llm_json(yt_llm_url, yt_llm_key, yt_llm_model, sys_prompt, payload, yt_llm_provider, timeout=180)
                    secs = obj.get('sections', []) if isinstance(obj, dict) else []
                    for sec in secs:
                        if isinstance(sec, dict):
                            section_summaries.append(sec)
                    logs.append(f"第 {idx}/{len(chunks)} 块摘要成功：{len(secs)} 段")
                except Exception as e:
                    # 某块失败时，用本地兜底摘要，不让整个功能失败。
                    first = chunk[0] if chunk else {'start': 0, 'text': ''}
                    section_summaries.append({
                        'time': format_youtube_time(first.get('start', 0)),
                        'title': '内容片段',
                        'summary': (first.get('text', '') or '')[:160]
                    })
                    logs.append(f"⚠️ 第 {idx}/{len(chunks)} 块 LLM 摘要失败，已用本地摘要兜底: {str(e)[:180]}")
            transcript_for_final = json.dumps(section_summaries, ensure_ascii=False)
            transcript_kind = 'section_summaries'
        else:
            transcript_for_final = format_windows_for_prompt(windows)
            transcript_kind = 'transcript_windows'

        sys_prompt_final = (
            "你是资深 YouTube 视频运营和内容编辑。根据 SRT 字幕内容生成可直接发布的中文 YouTube 视频简介。"
            "要求：1）只根据字幕内容，不要编造；2）简介说明这个短片是干什么的、适合谁看、能解决什么问题；"
            "3）生成章节索引，时间点必须来自字幕中的时间，第一章必须从 00:00 开始；"
            "4）章节标题简短清楚；5）返回严格 JSON，不要 Markdown。"
            "JSON 格式：{\"title\":\"...\",\"intro\":\"...\",\"description\":\"...\","
            "\"chapters\":[{\"time\":\"00:00\",\"title\":\"...\"}],\"tags\":[\"...\"],\"pinned_comment\":\"...\"}。"
        )
        user_obj = {
            "video_title_hint": title_hint,
            "style": style,
            "max_chapters": max_chapters,
            "include_tags": bool(include_tags),
            transcript_kind: transcript_for_final
        }
        result = call_chat_llm_json(
            yt_llm_url, yt_llm_key, yt_llm_model,
            sys_prompt_final,
            json.dumps(user_obj, ensure_ascii=False),
            yt_llm_provider,
            timeout=240
        )
        if not isinstance(result, dict):
            raise RuntimeError("模型返回不是 JSON 对象")

        chapters = safe_chapter_list(result.get('chapters', []), max_chapters=max_chapters)
        if not chapters:
            chapters = fallback_chapters_from_windows(windows, max_chapters=max_chapters)
        md = build_youtube_description_markdown(result, srt_path, chapters, include_tags=bool(include_tags))

        out_dir = os.path.dirname(srt_path)
        base = os.path.splitext(os.path.basename(srt_path))[0]
        out_path = os.path.join(out_dir, f"{base}_YouTube简介.md")
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(md)

        logs.append(f"✅ YouTube 简介已生成: {out_path}")
        return "\n".join(logs), out_path, md
    except Exception as e:
        return f"❌ 生成 YouTube 简介失败: {str(e)}", None, ""



# ================= 独立 YouTube 标题生成 =================

TITLE_STRENGTH_CHOICES = ["稳妥", "标准", "高点击", "XHigh"]
TITLE_SEARCH_PROVIDER_CHOICES = ["关闭", "Tavily", "Serper.dev", "Brave Search", "SerpAPI", "Bing Web Search", "SearxNG/自定义GET"]
TITLE_SEARCH_SCOPE_CHOICES = ["YouTube + 全网", "只搜 YouTube", "只搜全网"]
TITLE_AUDIENCE_TYPE_CHOICES = ["混合：普通用户 + 开发者", "泛AI工具用户", "开发者", "自建API/中转站用户"]
TITLE_TECH_DENSITY_CHOICES = ["低：尽量人话，不在标题放接口路径", "中：最多一个技术词", "高：允许开发者术语"]


def normalize_title_search_url(provider, raw_url=""):
    provider = str(provider or "关闭").strip()
    raw = str(raw_url or "").strip()
    if provider == "Tavily":
        return ensure_url_scheme(raw) if raw else "https://api.tavily.com/search"
    if provider == "Serper.dev":
        return ensure_url_scheme(raw) if raw else "https://google.serper.dev/search"
    if provider == "Brave Search":
        return ensure_url_scheme(raw) if raw else "https://api.search.brave.com/res/v1/web/search"
    if provider == "SerpAPI":
        return ensure_url_scheme(raw) if raw else "https://serpapi.com/search.json"
    if provider == "Bing Web Search":
        return ensure_url_scheme(raw) if raw else "https://api.bing.microsoft.com/v7.0/search"
    if provider == "SearxNG/自定义GET":
        return ensure_url_scheme(raw)
    return ""


def title_search_preview_text(provider, search_url, scope, max_results):
    final_url = normalize_title_search_url(provider, search_url)
    if provider == "关闭":
        return "实时搜索：关闭。标题生成只使用你粘贴的素材、URL 抓取内容和你的想法。"
    return (
        f"实时搜索：**{provider}**；搜索范围：**{scope}**；每轮最多结果：`{safe_int_range(max_results, 6, 1, 20)}`\n\n"
        f"实际搜索接口：`{final_url or '请填写搜索 API 地址'}`"
    )


def save_title_search_config(provider, search_url, search_key, scope, max_results):
    try:
        cfg = load_config()
        provider = provider or "关闭"
        final_url = normalize_title_search_url(provider, search_url)
        cfg.update({
            "title_search_provider": provider,
            "title_search_url": search_url,
            "title_search_key": search_key,
            "title_search_scope": scope or "YouTube + 全网",
            "title_search_max_results": safe_int_range(max_results, 6, 1, 20),
        })
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        if provider == "关闭":
            return "✅ 实时搜索已关闭并保存。"
        return (
            "✅ 标题实时搜索 API 配置已永久保存！\n\n"
            f"搜索服务：`{provider}`\n实际请求接口：`{final_url}`\n搜索范围：`{cfg['title_search_scope']}`\n结果数：`{cfg['title_search_max_results']}`"
        )
    except Exception as e:
        return f"❌ 保存失败: {e}"


def _compact_search_text(text, max_len=360):
    s = _strip_html_to_text(str(text or ""))
    s = re.sub(r"\s+", " ", s).strip()
    return s[:max_len] + ("…" if len(s) > max_len else "")


def _normalize_search_results(items, max_results=6):
    out = []
    seen = set()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("name") or item.get("headline") or "").strip()
        url = str(item.get("url") or item.get("link") or item.get("href") or "").strip()
        snippet = str(item.get("snippet") or item.get("description") or item.get("content") or item.get("body") or "").strip()
        if not title and not snippet:
            continue
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        out.append({"title": title[:120], "url": url, "snippet": _compact_search_text(snippet, 420)})
        if len(out) >= int(max_results):
            break
    return out


def _call_title_search_api(provider, search_url, search_key, query, max_results=6):
    provider = str(provider or "关闭").strip()
    if provider == "关闭":
        return []
    final_url = normalize_title_search_url(provider, search_url)
    if not final_url:
        raise RuntimeError("搜索 API 地址为空")
    max_results = safe_int_range(max_results, 6, 1, 20)
    query = str(query or "").strip()
    if not query:
        return []

    headers = {"User-Agent": "auto-editor-web title-search/1.0"}
    timeout = 25

    if provider == "Tavily":
        payload = {
            "api_key": search_key,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }
        r = requests.post(final_url, json=payload, timeout=timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Tavily HTTP {r.status_code}: {_compact_error_text(r.text)}")
        data = r.json()
        return _normalize_search_results(data.get("results") or [], max_results)

    if provider == "Serper.dev":
        headers.update({"X-API-KEY": search_key or "", "Content-Type": "application/json"})
        payload = {"q": query, "num": max_results}
        r = requests.post(final_url, headers=headers, json=payload, timeout=timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Serper HTTP {r.status_code}: {_compact_error_text(r.text)}")
        data = r.json()
        return _normalize_search_results(data.get("organic") or data.get("news") or [], max_results)

    if provider == "Brave Search":
        headers.update({"X-Subscription-Token": search_key or "", "Accept": "application/json"})
        r = requests.get(final_url, headers=headers, params={"q": query, "count": max_results}, timeout=timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Brave HTTP {r.status_code}: {_compact_error_text(r.text)}")
        data = r.json()
        return _normalize_search_results((data.get("web") or {}).get("results") or [], max_results)

    if provider == "SerpAPI":
        params = {"q": query, "api_key": search_key or "", "num": max_results}
        r = requests.get(final_url, params=params, timeout=timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"SerpAPI HTTP {r.status_code}: {_compact_error_text(r.text)}")
        data = r.json()
        return _normalize_search_results(data.get("organic_results") or data.get("news_results") or [], max_results)

    if provider == "Bing Web Search":
        headers.update({"Ocp-Apim-Subscription-Key": search_key or ""})
        r = requests.get(final_url, headers=headers, params={"q": query, "count": max_results}, timeout=timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Bing HTTP {r.status_code}: {_compact_error_text(r.text)}")
        data = r.json()
        return _normalize_search_results((data.get("webPages") or {}).get("value") or [], max_results)

    # SearxNG/自定义GET：默认假设返回 JSON，字段兼容 results/title/url/content。
    params = {"q": query, "format": "json"}
    if search_key:
        headers.update({"Authorization": f"Bearer {search_key}"})
    r = requests.get(final_url, headers=headers, params=params, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"搜索 HTTP {r.status_code}: {_compact_error_text(r.text)}")
    try:
        data = r.json()
    except Exception:
        return _normalize_search_results([{"title": query, "url": final_url, "snippet": _strip_html_to_text(r.text)}], max_results)
    return _normalize_search_results(data.get("results") or data.get("items") or data.get("organic") or [], max_results)


def _fallback_extract_title_search_keywords(reference_material, user_idea, max_queries=4):
    """
    本地兜底关键词提取：避免把整段想法直接拿去搜。
    只在 LLM 提炼失败或未配置时使用。
    """
    raw = "\n".join([str(user_idea or ""), str(reference_material or "")])
    raw = re.sub(r"https?://\S+", " ", raw)
    raw = re.sub(r"[\r\n\t]+", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()

    # 优先抓取常见产品/项目/API/模型名。
    candidates = []
    patterns = [
        r"[A-Za-z][A-Za-z0-9_.\-]{2,}(?:\s+[A-Za-z][A-Za-z0-9_.\-]{2,}){0,3}",
        r"[\u4e00-\u9fff]{2,12}(?:API|Token|模型|接口|白嫖|免费|额度|汇总|教程|项目|工具)",
        r"(?:免费|白嫖|API|Token|额度|中转站|AI模型|开源项目|GitHub|教程|汇总)[\u4e00-\u9fffA-Za-z0-9]{0,12}",
    ]
    for pat in patterns:
        for m in re.findall(pat, raw, flags=re.I):
            q = re.sub(r"\s+", " ", str(m)).strip()
            if 2 <= len(q) <= 38 and q not in candidates:
                candidates.append(q)

    # 再根据主题补几个更像搜索词的组合。
    topic_hints = []
    if any(k in raw.lower() for k in ["api", "token", "key", "tokens"]):
        topic_hints += ["免费 API token", "免费 AI API", "API 免费额度"]
    if "白嫖" in raw or "免费" in raw:
        topic_hints += ["白嫖 AI API", "免费使用 API 方法"]
    if "汇总" in raw or "全部" in raw or "所有" in raw:
        topic_hints += ["免费 API 汇总", "AI API 免费额度汇总"]
    if "github" in raw.lower():
        topic_hints += ["GitHub 免费 API 项目"]

    for q in topic_hints:
        if q not in candidates:
            candidates.append(q)

    # 兜底：取用户想法前几个关键词，不超过 30 字。
    if not candidates and raw:
        tokens = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", raw)
        joined = " ".join(tokens[:6]).strip()
        if joined:
            candidates.append(joined[:36])

    # 去掉太泛的词，并限制数量。
    bad = {"我", "我们", "视频", "观众", "内容", "这个", "那个", "目前", "知道", "讲解"}
    out = []
    for q in candidates:
        q = q.strip(" ,，。；;、")
        if not q or q in bad:
            continue
        if q not in out:
            out.append(q)
        if len(out) >= max_queries:
            break
    return out


def _build_title_search_queries_from_keywords(keywords, scope):
    scope = str(scope or "YouTube + 全网")
    queries = []
    for kw in keywords or []:
        kw = re.sub(r"\s+", " ", str(kw or "")).strip()
        if not kw:
            continue
        # 防止搜索 API 收到整段长文本。
        if len(kw) > 42:
            kw = kw[:42]
        if "YouTube" in scope:
            queries.append(f"site:youtube.com {kw}")
        if "全网" in scope:
            queries.append(kw)
        if "YouTube" not in scope and "全网" not in scope:
            queries.append(kw)

    out = []
    for q in queries:
        if q and q not in out:
            out.append(q)
    return out[:8]


def ai_extract_title_search_keywords(reference_material, user_idea, explicit_query,
                                     title_llm_url, title_llm_key, title_llm_model,
                                     title_llm_provider="自动识别"):
    """
    用标题生成 LLM 先把长素材/想法压缩成 3-5 个高质量搜索关键词。
    重点：不再把整段用户想法直接扔给搜索 API。
    """
    # 用户手动填了搜索关键词时，尊重用户；支持用换行/逗号/分号分隔多个关键词。
    manual = str(explicit_query or "").strip()
    if manual:
        parts = re.split(r"[\n,，;；]+", manual)
        keywords = []
        for p in parts:
            q = re.sub(r"\s+", " ", p).strip()
            if q and q not in keywords:
                keywords.append(q[:42])
        return keywords[:5], "✍️ 使用你手动填写的搜索关键词，没有再让 AI 提炼。"

    fallback = _fallback_extract_title_search_keywords(reference_material, user_idea, max_queries=5)

    if not (title_llm_url and title_llm_key and title_llm_model):
        return fallback, "⚠️ 未配置标题生成 LLM，已使用本地规则提取短搜索词。"

    raw_ref = str(reference_material or "")
    raw_idea = str(user_idea or "")
    # 给 LLM 的内容要短，不要把长文章整篇塞进去。
    compact_ref = re.sub(r"https?://\S+", " ", raw_ref)
    compact_ref = re.sub(r"\s+", " ", compact_ref).strip()
    compact_idea = re.sub(r"\s+", " ", raw_idea).strip()
    if len(compact_ref) > 1800:
        compact_ref = compact_ref[:1800] + "…"
    if len(compact_idea) > 900:
        compact_idea = compact_idea[:900] + "…"

    sys_prompt = (
        "你是 YouTube 选题调研助手。请根据用户的视频想法和素材，提炼适合实时搜索的关键词。"
        "目标是搜到类似主题的 YouTube 标题、竞品内容、最新资料。"
        "不要把用户整段话当关键词。不要生成太长搜索句。"
        "必须只返回 JSON，不要 Markdown。"
        "JSON 结构：{\"queries\":[\"关键词1\",\"关键词2\",\"关键词3\"]}。"
        "要求：1) 生成 3-5 个；2) 每个关键词 4-24 个中文字符或 2-6 个英文词；"
        "3) 关键词要聚焦核心主题、产品名、API名、痛点；4) 适合搜索引擎，而不是标题文案；"
        "5) 如果主题是免费 API/token，关键词应包含 免费 API、free API credits、API token 等方向。"
    )
    payload = {
        "user_idea": compact_idea,
        "reference_excerpt": compact_ref,
        "fallback_keywords": fallback,
    }

    try:
        obj = call_chat_llm_json(
            title_llm_url, title_llm_key, title_llm_model,
            sys_prompt, payload,
            llm_provider=title_llm_provider,
            timeout=60
        )
        raw_queries = []
        if isinstance(obj, dict):
            raw_queries = obj.get("queries") or obj.get("keywords") or []
        elif isinstance(obj, list):
            raw_queries = obj
        keywords = []
        for q in raw_queries:
            q = re.sub(r"\s+", " ", str(q or "")).strip()
            q = q.strip(" ,，。；;、")
            if not q:
                continue
            if len(q) > 42:
                q = q[:42]
            if q not in keywords:
                keywords.append(q)
            if len(keywords) >= 5:
                break
        if keywords:
            return keywords, "🧠 已用 AI 将素材/想法提炼为短搜索关键词：" + " / ".join(keywords)
        return fallback, "⚠️ AI 没有返回有效搜索关键词，已使用本地规则提取。"
    except Exception as e:
        return fallback, f"⚠️ AI 提炼搜索关键词失败，已使用本地规则：{_short_error_text(e)}"


def build_realtime_search_context(reference_material, user_idea, explicit_query, enable_search, provider, search_url, search_key, scope, max_results,
                                  title_llm_url="", title_llm_key="", title_llm_model="", title_llm_provider="自动识别"):
    logs = []
    if not enable_search or provider == "关闭":
        logs.append("ℹ️ 实时搜索未启用，标题生成不会联网搜索类似主题。")
        return "", "\n".join(logs)

    keywords, keyword_log = ai_extract_title_search_keywords(
        reference_material=reference_material,
        user_idea=user_idea,
        explicit_query=explicit_query,
        title_llm_url=title_llm_url,
        title_llm_key=title_llm_key,
        title_llm_model=title_llm_model,
        title_llm_provider=title_llm_provider
    )
    if keyword_log:
        logs.append(keyword_log)

    queries = _build_title_search_queries_from_keywords(keywords, scope)
    if not queries:
        logs.append("⚠️ 实时搜索已启用，但没有可用搜索关键词；已跳过搜索。")
        return "", "\n".join(logs)

    logs.append(f"🌐 实时搜索已启用：{provider} / {scope}")
    logs.append("🔎 实际搜索词： " + " | ".join(queries))

    all_results = []
    seen_urls = set()
    per_query = max(1, min(8, safe_int_range(max_results, 6, 1, 20)))

    for q in queries:
        try:
            results = _call_title_search_api(provider, search_url, search_key, q, per_query)
            logs.append(f"🔎 搜索：{q} → {len(results)} 条")
            for r in results:
                key = r.get("url") or (r.get("title"), r.get("snippet"))
                if key in seen_urls:
                    continue
                seen_urls.add(key)
                r["query"] = q
                all_results.append(r)
        except Exception as e:
            logs.append(f"⚠️ 搜索失败：{q} → {_compact_error_text(str(e), 300)}")

    if not all_results:
        logs.append("⚠️ 实时搜索没有拿到有效结果，继续使用你提供的素材生成标题。")
        return "", "\n".join(logs)

    # 粗过滤低质量结果：去掉空标题、过短标题、明显无关的首页/频道页。
    filtered = []
    for r in all_results:
        title = str(r.get("title") or "").strip()
        url = str(r.get("url") or "").strip()
        snippet = str(r.get("snippet") or "").strip()
        if len(title) < 4:
            continue
        if re.search(r"/(channel|user|c)/?$", url):
            continue
        # 搜 YouTube 时尽量优先视频页或包含标题/摘要的信息页。
        score = 0
        if "youtube.com/watch" in url or "youtu.be/" in url:
            score += 3
        if any(k.lower() in (title + " " + snippet).lower() for k in keywords):
            score += 2
        if "API" in title.upper() or "token" in title.lower() or "免费" in title or "白嫖" in title:
            score += 1
        rr = dict(r)
        rr["_score"] = score
        filtered.append(rr)

    filtered.sort(key=lambda x: x.get("_score", 0), reverse=True)
    selected = filtered[:safe_int_range(max_results, 6, 1, 20)] or all_results[:safe_int_range(max_results, 6, 1, 20)]

    lines = [
        "下面是实时搜索得到的类似主题参考。请只参考标题结构、角度和关键词，不要照抄："
    ]
    for idx, r in enumerate(selected, start=1):
        lines.append(f"{idx}. 标题：{r.get('title','')}")
        if r.get("url"):
            lines.append(f"   URL：{r.get('url')}")
        if r.get("snippet"):
            lines.append(f"   摘要：{r.get('snippet')}")
        if r.get("query"):
            lines.append(f"   来源搜索词：{r.get('query')}")

    logs.append(f"✅ 已整理实时搜索参考结果 {len(selected)} 条。")
    return "\n".join(lines), "\n".join(logs)


def test_title_search_api(provider, search_url, search_key, scope, max_results, test_query):
    try:
        if provider == "关闭":
            return "ℹ️ 搜索 API 当前为关闭。"
        query = str(test_query or "AI 工具 YouTube 标题").strip()
        results = _call_title_search_api(provider, search_url, search_key, query, safe_int_range(max_results, 6, 1, 10))
        final_url = normalize_title_search_url(provider, search_url)
        lines = [
            "### 🔎 标题实时搜索 API 测试",
            f"搜索服务：`{provider}`",
            f"实际接口：`{final_url}`",
            f"测试关键词：`{query}`",
            f"返回结果：`{len(results)}` 条",
            ""
        ]
        for i, r in enumerate(results[:5], start=1):
            lines.append(f"{i}. **{r.get('title','')}**")
            if r.get('url'):
                lines.append(f"   - {r.get('url')}")
            if r.get('snippet'):
                lines.append(f"   - {r.get('snippet')}")
        return "\n".join(lines)
    except Exception as e:
        return f"❌ 搜索 API 测试失败：{_compact_error_text(str(e), 700)}"


def save_title_llm_config(title_llm_url, title_llm_provider, title_llm_model, title_llm_key):
    try:
        cfg = load_config()
        provider, final_url = resolve_llm_endpoint(title_llm_url, title_llm_model, title_llm_provider)
        cfg.update({
            "title_llm_url": title_llm_url,
            "title_llm_provider": title_llm_provider,
            "title_llm_model": title_llm_model,
            "title_llm_key": title_llm_key,
        })
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return (
            "✅ 标题生成 LLM 配置已永久保存！\n\n"
            f"识别协议：`{provider}`\n实际请求接口：`{final_url}`\n"
            f"模型：`{title_llm_model}`"
        )
    except Exception as e:
        return f"❌ 保存失败: {e}"


def _extract_urls_from_text(text):
    raw = str(text or "")
    urls = re.findall(r'https?://[^\s\]\)\}\>"\'，。；、]+', raw)
    out = []
    seen = set()
    for u in urls:
        u = u.strip().rstrip('.,;，。；、)）]】')
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out[:8]


def _strip_html_to_text(html):
    html = re.sub(r'(?is)<script[^>]*>.*?</script>', ' ', str(html or ''))
    html = re.sub(r'(?is)<style[^>]*>.*?</style>', ' ', html)
    html = re.sub(r'(?is)<noscript[^>]*>.*?</noscript>', ' ', html)
    html = re.sub(r'(?s)<[^>]+>', ' ', html)
    html = html.replace('&nbsp;', ' ').replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
    html = re.sub(r'\s+', ' ', html).strip()
    return html


def _github_readme_candidates(url):
    try:
        m = re.search(r'github\.com/([^/\s]+)/([^/\s#?]+)', url)
        if not m:
            return []
        owner = m.group(1)
        repo = m.group(2).replace('.git', '')
        names = ['README.md', 'readme.md', 'README.zh-CN.md', 'README_CN.md']
        branches = ['main', 'master']
        out = []
        for branch in branches:
            for name in names:
                out.append(f'https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{name}')
        return out
    except Exception:
        return []


def _fetch_reference_url_text(url, max_chars=2200):
    """轻量抓取用户提供的 URL/GitHub README，只作为标题生成参考；不是全网搜索。"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (auto-editor-web title helper)',
        'Accept': 'text/html,text/plain,application/json,*/*',
    }
    candidates = _github_readme_candidates(url) or [url]
    last_err = None
    for target in candidates[:10]:
        try:
            r = requests.get(target, headers=headers, timeout=12)
            if r.status_code != 200 or not r.text:
                last_err = f'HTTP {r.status_code}'
                continue
            ctype = (r.headers.get('Content-Type') or '').lower()
            body = r.text
            if 'html' in ctype or '<html' in body[:500].lower():
                body = _strip_html_to_text(body)
            else:
                body = re.sub(r'\s+', ' ', body).strip()
            if len(body) > max_chars:
                body = body[:max_chars] + '…'
            if body:
                return f'URL: {target}\n{body}'
        except Exception as e:
            last_err = str(e)
            continue
    return f'URL: {url}\n抓取失败: {last_err or "未知错误"}'


def build_title_reference_context(reference_material, allow_url_fetch=True, max_total_chars=9000):
    logs = []
    raw = str(reference_material or '').strip()
    pieces = []
    if raw:
        pieces.append('【用户直接提供的素材/参考标题/文章内容】\n' + raw[:5000])
    urls = _extract_urls_from_text(raw)
    if allow_url_fetch and urls:
        logs.append(f'🔎 检测到 {len(urls)} 个 URL，正在轻量抓取公开页面/GitHub README 作为参考。')
        fetched = []
        for u in urls:
            fetched.append(_fetch_reference_url_text(u, max_chars=2200))
        pieces.append('【从用户提供 URL 轻量抓取的参考内容】\n' + '\n\n---\n\n'.join(fetched))
    elif urls:
        logs.append(f'ℹ️ 检测到 {len(urls)} 个 URL，但未勾选抓取 URL 内容，仅把链接文本交给 AI 参考。')
    else:
        logs.append('ℹ️ 未检测到 URL，将只基于你粘贴的素材和想法生成标题。')
    context = '\n\n'.join(pieces).strip()
    if len(context) > max_total_chars:
        context = context[:max_total_chars] + '\n…'
        logs.append(f'🧩 参考内容较长，已压缩到 {max_total_chars} 字符以内。')
    return context, '\n'.join(logs)


def _title_strength_rule(strength):
    s = str(strength or '标准')
    if s.lower() == 'xhigh' or s == 'XHigh':
        return (
            'XHigh：标题可以更大胆、更有冲突、更强结果导向和好奇心，但不能虚假承诺，不能标题党到和内容不符。'
            '允许使用反差、悬念、强对比、数字、疑问句、痛点和结果。'
        )
    if s == '高点击':
        return '高点击：强化利益点、痛点、对比和好奇心，但保持可信，不夸张。'
    if s == '稳妥':
        return '稳妥：偏专业、准确、克制，适合长期品牌和教程内容。'
    return '标准：兼顾点击率、可信度和清晰表达。'


def _normalize_title_items(obj, count=10):
    if isinstance(obj, dict):
        items = obj.get('titles') or obj.get('items') or obj.get('candidates') or obj.get('result') or []
    else:
        items = obj if isinstance(obj, list) else []
    out = []
    for i, item in enumerate(items, start=1):
        if isinstance(item, str):
            title = item.strip()
            angle = ''
            reason = ''
            category = ''
            why_click = ''
            risk_level = ''
        elif isinstance(item, dict):
            title = str(item.get('title') or item.get('name') or item.get('text') or '').strip()
            angle = str(item.get('angle') or item.get('方向') or item.get('style') or item.get('category') or '').strip()
            category = str(item.get('category') or item.get('group') or item.get('分组') or '').strip()
            reason = str(item.get('reason') or item.get('理由') or item.get('why') or '').strip()
            why_click = str(item.get('why_click') or item.get('click_point') or item.get('点击点') or '').strip()
            risk_level = str(item.get('risk_level') or item.get('risk') or item.get('风险') or '').strip()
        else:
            continue
        if not title:
            continue
        title = _repair_generated_title_text(title)
        if title and not any(x['title'] == title for x in out):
            out.append({
                'id': len(out) + 1,
                'title': title,
                'category': category,
                'angle': angle,
                'reason': reason,
                'why_click': why_click,
                'risk_level': risk_level
            })
        if len(out) >= int(count):
            break
    return out


def _format_title_candidates_md(items):
    lines = ['# YouTube 视频标题候选', '']
    current_category = None
    for item in items or []:
        category = item.get('category') or item.get('angle') or ''
        if category and category != current_category:
            lines.append(f"## {category}")
            lines.append('')
            current_category = category
        lines.append(f"{item['id']}. {item['title']}")
        if item.get('angle') and item.get('angle') != item.get('category'):
            lines.append(f"   - 方向：{item['angle']}")
        if item.get('why_click'):
            lines.append(f"   - 点击点：{item['why_click']}")
        if item.get('risk_level'):
            lines.append(f"   - 风险：{item['risk_level']}")
        if item.get('reason'):
            lines.append(f"   - 理由：{item['reason']}")
        lines.append('')
    return '\n'.join(lines).strip() + '\n'


def _fallback_title_strategy_brief(reference_context, realtime_context, user_idea, title_strength):
    joined = '\n'.join([str(user_idea or ''), str(reference_context or ''), str(realtime_context or '')])
    number_hooks = []
    for pat in [r'\d+\s*亿\s*Token', r'\d+\s*万\s*Token', r'\d+\s*个(?:平台|工具|项目|API)', r'20\d{2}']:
        number_hooks.extend(re.findall(pat, joined, flags=re.I))
    number_hooks = list(dict.fromkeys(number_hooks))[:6]
    must_include = []
    for kw in ['免费AI API', '免费 API', 'API', 'Token', 'FreeLLMAPI', '备用线路', '中转站', '申请教程', 'GitHub', '开源项目']:
        if kw.lower() in joined.lower() and kw not in must_include:
            must_include.append(kw)
    if not must_include:
        must_include = ['核心收益', '教程', '实操']
    click_hooks = number_hooks + [x for x in ['免费', '零成本', '最全清单', '手把手', '备用线路', '一次整合', '避坑'] if x in joined or title_strength in ['高点击', 'XHigh']]
    return {
        'core_topic': str(user_idea or '').strip()[:120] or '用户提供的视频主题',
        'target_audience': ['中文 YouTube 科技观众', '开发者', 'AI 工具玩家'],
        'click_hooks': list(dict.fromkeys(click_hooks))[:10],
        'pain_points': ['信息分散', '步骤复杂', '额度限制', '不知道是否值得做'],
        'must_include': must_include[:10],
        'avoid': ['虚假承诺', '没有来源的绝对化说法', '标题太像项目说明书', '过度夸张']
    }


def _build_title_strategy_brief(reference_context, realtime_context, user_idea, channel_position, target_audience,
                                title_style, title_strength, title_llm_url, title_llm_key, title_llm_model,
                                title_llm_provider='自动识别'):
    fallback = _fallback_title_strategy_brief(reference_context, realtime_context, user_idea, title_strength)
    if not (title_llm_url and title_llm_key and title_llm_model):
        return fallback, 'ℹ️ 未配置标题 LLM，使用本地规则生成标题策略 Brief。'

    sys_prompt = (
        '你是资深中文 YouTube 科技频道策划。你的任务不是写标题，而是先做标题策略 Brief。'
        '请根据用户素材、用户想法、URL/GitHub 内容和实时搜索结果，提炼标题应该抓住的核心卖点。'
        '必须只返回 JSON，不要 Markdown，不要解释。'
        'JSON 结构：{"core_topic":"核心主题","target_audience":["观众"],"click_hooks":["点击锚点"],'
        '"pain_points":["痛点"],"must_include":["必须出现或优先使用的词"],"avoid":["避免事项"],'
        '"verified_facts":["有素材或搜索依据的事实"],"uncertain_claims":["需要谨慎表达的事实"]}'
        '要求：1) 明确数字、结果、稀缺性、教程收益；2) 搜索结果只能作为依据，不能捏造；'
        '3) 如果数字来自用户输入或搜索结果可以列入 verified_facts，否则放入 uncertain_claims；'
        '4) 避免平淡总结，提炼真正适合标题的点击锚点；5) 如果面向普通观众，要把技术术语转换为收益表达。'
    )
    payload = {
        'channel_position': channel_position,
        'target_audience': target_audience,
        'title_style': title_style,
        'title_strength': title_strength,
        'user_idea_and_focus': str(user_idea or '').strip()[:2500],
        'reference_context': str(reference_context or '').strip()[:5000],
        'realtime_search_results': str(realtime_context or '').strip()[:5000],
    }
    try:
        obj = call_chat_llm_json(title_llm_url, title_llm_key, title_llm_model, sys_prompt, payload, title_llm_provider, timeout=100)
        if not isinstance(obj, dict):
            return fallback, '⚠️ 标题策略 Brief 返回格式无效，已使用本地规则。'
        for k, v in fallback.items():
            if not obj.get(k):
                obj[k] = v
        return obj, '🧭 已先生成标题策略 Brief：卖点、痛点、点击锚点、风险边界已提炼。'
    except Exception as e:
        return fallback, f'⚠️ 标题策略 Brief 生成失败，已使用本地规则：{_short_error_text(e)}'


def _format_title_strategy_brief_for_prompt(brief):
    try:
        return json.dumps(brief or {}, ensure_ascii=False, indent=2)[:5000]
    except Exception:
        return str(brief or '')[:5000]


def _title_group_instruction(count):
    count = int(count or 10)
    if count == 10:
        return '必须分成三组：A 点击率导向 4 个；B 收藏清单导向 3 个；C 教程落地导向 3 个。'
    return '必须尽量分成三组：A 点击率导向；B 收藏清单导向；C 教程落地导向。每组数量尽量均衡。'


def _repair_generated_title_text(title):
    """修复标题模型/后处理导致的开头丢字，并清理编号前缀。

    之前用了 `^[\d\.、\-\s]+`，会把 `12家` 删成 `家`，
    或把 `1个OpenAI兼容端点` 删成 `个OpenAI兼容端点`。
    这里只删除真正的编号前缀，不删除正文开头的数字。
    """
    t = str(title or '').strip()
    # 删除模型可能返回的标签/引号
    t = re.sub(r'^(标题|title)\s*[:：]\s*', '', t, flags=re.I).strip()
    t = t.strip(' \"“”‘’`')
    # 只删除列表编号：1. / 1、/ 1) / （1）/ ①，不能删正文里的 12家、2026。
    t = re.sub(r'^(?:[（(]?\d{1,2}[）).、:：]\s+|[①②③④⑤⑥⑦⑧⑨⑩]\s*)', '', t).strip()
    # 修复已经被旧逻辑或模型输出弄坏的常见开头。
    t = re.sub(r'^个(?=[A-Za-z0-9/])', '一个', t)
    t = re.sub(r'^家(?=(?:主流|免费|AI|API|平台|大模型))', '12家', t)
    t = re.sub(r'^个平台', '12个平台', t)
    t = re.sub(r'^个平台', '12个平台', t)
    return t.strip()


def _technical_density_rule(technical_density, audience_type):
    density = str(technical_density or '')
    audience = str(audience_type or '')
    base = f'观众类型：{audience or "混合"}。'
    if density.startswith('低'):
        return (
            base + '技术词密度：低。最终标题必须尽量人话，优先让普通 AI 工具用户也想点。'
            '标题主句避免出现 /v1/chat/completions、base_url、endpoint、SDK、OpenAI兼容端点。'
            '这些技术词可以放在 angle/reason/why_click 里解释，但标题本身最多出现 FreeLLMAPI 或 API。'
        )
    if density.startswith('中'):
        return (
            base + '技术词密度：中。每个标题最多出现一个开发者术语，例如 FreeLLMAPI、API、base_url、OpenAI兼容。'
            '标题必须先讲观众收益，再讲技术名词。'
        )
    return (
        base + '技术词密度：高。允许使用开发者术语，但仍要像 YouTube 标题，不要像 README 小节标题。'
        '技术词要服务于点击点，不要堆满接口路径。'
    )


def _human_title_rewrite_rule():
    return (
        '最终标题要像中文 YouTube 科技视频标题，而不是技术文档标题。'
        '优先使用：我把…、别再…、一口气…、从0…、全流程…、最新清单、免费额度、备用Token池、手把手申请。'
        '少用晦涩接口路径；如果必须提到接口路径，也要放在标题后半段，且不能每个标题都出现。'
        '标题要有“点进来能得到什么”的结果感。'
    )


def generate_youtube_title_candidates(reference_material, user_idea, channel_position, target_audience,
                                      title_audience_type, title_technical_density,
                                      title_style, title_strength, title_count, allow_url_fetch,
                                      enable_realtime_search, title_search_query, title_search_provider,
                                      title_search_url, title_search_key, title_search_scope, title_search_max_results,
                                      title_llm_url, title_llm_key, title_llm_model, title_llm_provider='自动识别'):
    logs = []
    try:
        count = safe_int_range(title_count, 10, 3, 20)
        if not (title_llm_url and title_llm_key and title_llm_model):
            return '❌ 请先填写标题生成 LLM 的 API URL / Key / 模型名。', '', None, gr.update(choices=[], value=None), [], ''
        if not str(reference_material or '').strip() and not str(user_idea or '').strip():
            return '❌ 请至少填写素材/参考内容，或者填写你的想法和侧重。', '', None, gr.update(choices=[], value=None), [], ''

        reference_context, ref_log = build_title_reference_context(reference_material, bool(allow_url_fetch))
        if ref_log:
            logs.append(ref_log)

        realtime_context, search_log = build_realtime_search_context(
            reference_material=reference_material,
            user_idea=user_idea,
            explicit_query=title_search_query,
            enable_search=bool(enable_realtime_search),
            provider=title_search_provider,
            search_url=title_search_url,
            search_key=title_search_key,
            scope=title_search_scope,
            max_results=title_search_max_results,
            title_llm_url=title_llm_url,
            title_llm_key=title_llm_key,
            title_llm_model=title_llm_model,
            title_llm_provider=title_llm_provider,
        )
        if search_log:
            logs.append(search_log)

        strength_rule = _title_strength_rule(title_strength)
        tech_rule = _technical_density_rule(title_technical_density, title_audience_type)
        logs.append(f'🎚️ 标题强度: {title_strength}')
        logs.append(f'👥 观众类型: {title_audience_type}；技术词密度: {title_technical_density}')

        title_brief, brief_log = _build_title_strategy_brief(
            reference_context=reference_context,
            realtime_context=realtime_context,
            user_idea=user_idea,
            channel_position=channel_position,
            target_audience=f"{target_audience}；观众类型：{title_audience_type}；技术词密度：{title_technical_density}",
            title_style=title_style,
            title_strength=title_strength,
            title_llm_url=title_llm_url,
            title_llm_key=title_llm_key,
            title_llm_model=title_llm_model,
            title_llm_provider=title_llm_provider,
        )
        logs.append(brief_log)
        logs.append('🧭 角色设定: 资深 YouTube 博主 + 标题策划；先拆卖点/痛点/点击锚点，再分组生成标题。')

        sys_prompt = (
            '你是资深中文 YouTube 科技频道博主和标题策划，不是普通文案助手。'
            '你的任务不是总结素材，而是根据用户主题、搜索结果和标题策略 Brief，生成适合 YouTube 的高点击标题。'
            '必须优先围绕：结果感、数字感、稀缺感、教程落地感、收藏价值。'
            '在生成标题前，你已经收到 title_strategy_brief，其中包含 core_topic、click_hooks、pain_points、must_include、avoid、verified_facts、uncertain_claims。'
            '标题必须尽量使用 brief 里的强点击锚点，例如年份、数量、Token、免费、清单、教程、备用线路等；但不能虚构。'
            '如果某个数字或绝对化说法没有依据，只能谨慎表达，不能写成确定事实。'
            '如果提供了实时搜索结果，你要参考其中的标题结构、选题角度和表达方式，但不能照抄。'
            '必须只返回 JSON，不要 Markdown，不要解释。'
            'JSON 结构：{"titles":[{"title":"标题","category":"A 点击率导向/B 收藏清单导向/C 教程落地导向","angle":"标题方向","why_click":"点击点","risk_level":"低/中/高 + 原因","reason":"为什么值得选"}]}。'
            f'必须生成 {count} 个标题。'
            f'{_title_group_instruction(count)}'
            '标题要求：中文为主；适合 YouTube；不能照抄用户给的别人标题；不能虚假承诺；不要太长；'
            '不要生成平淡的总结标题，不要只写项目介绍；每个标题方向要有明显差异，方便用户挑选。'
            '必须先把技术表达重写成人话标题：标题主句讲收益、结果、痛点或清单价值，技术细节放到后半句或解释字段。'
            '如果标题开头是数量，必须保留完整数字和量词，例如“12家”“9个平台”“2026最新”，绝不能输出“家主流”“个OpenAI”这种残缺开头。'
            f'强度规则：{strength_rule}'
            f'技术词规则：{tech_rule}'
            f'人话标题规则：{_human_title_rewrite_rule()}'
        )
        payload = {
            'channel_position': channel_position,
            'target_audience': target_audience,
            'audience_type': title_audience_type,
            'technical_density': title_technical_density,
            'technical_density_rule': tech_rule,
            'title_style': title_style,
            'title_strength': title_strength,
            'title_strategy_brief': title_brief,
            'title_strategy_brief_text': _format_title_strategy_brief_for_prompt(title_brief),
            'user_idea_and_focus': str(user_idea or '').strip(),
            'reference_material_and_fetched_context': reference_context,
            'realtime_search_results_reference': realtime_context,
            'required_count': count,
        }

        obj = None
        for attempt in range(1, 4):
            try:
                obj = call_chat_llm_json(title_llm_url, title_llm_key, title_llm_model, sys_prompt, payload, title_llm_provider, timeout=120)
                logs.append(f'🧠 标题生成成功，第 {attempt}/3 次请求。')
                break
            except Exception as e:
                logs.append(f'⚠️ 标题生成第 {attempt}/3 次失败：{_short_error_text(e)}')
                time.sleep(min(2 * attempt, 6))

        items = _normalize_title_items(obj, count=count)
        if not items:
            return '\n'.join(logs + ['❌ 模型没有返回有效标题候选。']), '', None, gr.update(choices=[], value=None), [], ''

        md = _format_title_candidates_md(items)
        ts = time.strftime('%Y%m%d_%H%M%S')
        out_path = os.path.join(RUNTIME_DIR, f'youtube_title_candidates_{ts}.md')
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(md)
        choices = [f"{x['id']}. {x['title']}" for x in items]
        logs.append(f'✅ 已生成 {len(items)} 个标题候选。')
        logs.append('📌 输出已按点击率 / 收藏清单 / 教程落地三个方向组织，并包含点击点与风险提示。')
        logs.append(f'📝 候选标题已保存: {out_path}')
        return '\n'.join(logs), md, out_path, gr.update(choices=choices, value=choices[0] if choices else None), items, items[0]['title']
    except Exception as e:
        return f'❌ 生成标题失败: {str(e)}', '', None, gr.update(choices=[], value=None), [], ''


def select_youtube_title_candidate(choice, title_items):
    try:
        if not choice or not title_items:
            return ''
        m = re.match(r'^(\d+)\.', str(choice).strip())
        if m:
            idx = int(m.group(1))
            for item in title_items:
                if int(item.get('id', 0)) == idx:
                    return item.get('title', '')
        # 兜底：按完整标题匹配
        for item in title_items:
            if item.get('title') and item.get('title') in str(choice):
                return item.get('title', '')
    except Exception:
        pass
    return ''

def _pick_blog_title(title_source, selected_title, manual_title, user_idea=""):
    source = str(title_source or "使用已选择标题").strip()
    if source.startswith("手动"):
        title = str(manual_title or "").strip()
    else:
        title = str(selected_title or "").strip() or str(manual_title or "").strip()
    if not title:
        # 兜底从想法第一行取一个短主题，但仍提示用户最好填写标题。
        raw = str(user_idea or "").strip().splitlines()
        title = raw[0].strip()[:60] if raw else ""
    return title


def _format_grounding_warning(require_sources, realtime_context):
    if not require_sources:
        return ""
    if not str(realtime_context or "").strip():
        return (
            "❌ 你勾选了【必须基于实时搜索来源】，但没有拿到有效搜索参考。\n"
            "请先启用实时搜索 API，或填写更明确的搜索关键词。"
        )
    return ""


def _blog_output_mode_rule(mode):
    mode = str(mode or "文案大纲")
    if mode == "完整博客草稿":
        return "输出一篇结构完整的中文博客草稿，包含标题、导语、正文小节、结论和参考来源。"
    if mode == "视频口播稿大纲":
        return "输出适合 YouTube 视频讲解的口播稿大纲，包含开场钩子、分段讲解、过渡语、结尾 CTA。"
    if mode == "博客大纲":
        return "输出适合后续扩写成博客文章的大纲，包含 H2/H3 层级、每节要点和引用依据。"
    return "输出适合拍视频前整理思路的文案大纲，包含核心观点、论据、结构和注意事项。"


def _blog_style_rule(style):
    style = str(style or "客观科普")
    if style == "科技教程":
        return "风格偏教程实操，步骤清楚，适合技术/工具类观众。"
    if style == "观点分析":
        return "风格偏观点分析，但观点必须由搜索结果或用户素材支撑，不能凭空下结论。"
    if style == "爆款口播":
        return "风格偏 YouTube 口播，开头要有钩子，但事实必须保守准确，不能夸大。"
    if style == "专业博客":
        return "风格偏专业博客，结构清晰，表达克制，强调事实依据和来源。"
    return "风格偏客观科普，准确、清楚、克制。"


def generate_blog_copy_from_title(
    title_source,
    selected_title,
    manual_title,
    reference_material,
    user_idea,
    channel_position,
    target_audience,
    blog_mode,
    blog_style,
    blog_search_query,
    require_sources,
    allow_url_fetch,
    enable_realtime_search,
    title_search_provider,
    title_search_url,
    title_search_key,
    title_search_scope,
    title_search_max_results,
    title_llm_url,
    title_llm_key,
    title_llm_model,
    title_llm_provider="自动识别"
):
    """标题模块下的博客/文案生成：先聚合搜索，再让 AI 生成有依据的大纲/草稿。"""
    logs = []
    try:
        if not (title_llm_url and title_llm_key and title_llm_model):
            return "❌ 请先填写标题/文案生成 LLM 的 API URL / Key / 模型名。", "", None

        chosen_title = _pick_blog_title(title_source, selected_title, manual_title, user_idea)
        if not chosen_title:
            return "❌ 请先选择一个标题，或手动填写一个标题/主题。", "", None

        logs.append(f"🧷 文案主题/标题：{chosen_title}")
        logs.append(f"📝 生成类型：{blog_mode}；风格：{blog_style}")

        reference_context, ref_log = build_title_reference_context(reference_material, bool(allow_url_fetch), max_total_chars=9000)
        if ref_log:
            logs.append(ref_log)

        # 博客/文案生成必须更重视搜索依据：搜索词以标题为主，用户想法和素材为辅。
        merged_idea = (
            f"标题/主题：{chosen_title}\n\n"
            f"用户侧重：{str(user_idea or '').strip()}\n\n"
            f"频道定位：{str(channel_position or '').strip()}\n"
            f"目标观众：{str(target_audience or '').strip()}"
        )
        explicit_query = str(blog_search_query or "").strip()
        if not explicit_query:
            # 不填时，把标题作为强约束交给关键词提炼器，而不是把全文想法丢给搜索 API。
            explicit_query = chosen_title

        realtime_context, search_log = build_realtime_search_context(
            reference_material=reference_material,
            user_idea=merged_idea,
            explicit_query=explicit_query,
            enable_search=bool(enable_realtime_search),
            provider=title_search_provider,
            search_url=title_search_url,
            search_key=title_search_key,
            scope=title_search_scope,
            max_results=title_search_max_results,
            title_llm_url=title_llm_url,
            title_llm_key=title_llm_key,
            title_llm_model=title_llm_model,
            title_llm_provider=title_llm_provider,
        )
        if search_log:
            logs.append(search_log)

        grounding_error = _format_grounding_warning(require_sources, realtime_context)
        if grounding_error:
            return "\n".join(logs + [grounding_error]), "", None

        sys_prompt = (
            "你是资深中文 YouTube 博主、科技博客作者和事实核查型内容编辑。"
            "你的任务是根据用户选择/填写的标题，结合用户素材、URL抓取内容和实时搜索结果，生成博客/视频文案大纲。"
            "重要原则："
            "1) 实时搜索结果和用户提供素材是主要依据；不能主观臆造事实、数字、产品能力、价格、政策或时间信息；"
            "2) 搜索结果没有明确支持的内容，必须标注【待核实】或不要写；"
            "3) 输出要区分【已由资料支持】和【建议表达/个人观点】；"
            "4) 如果引用某个事实，在句末标注来源编号，例如 [来源1]；"
            "5) 不要照抄搜索结果标题，不要生成虚假结论；"
            "6) 必须只返回 JSON，不要 Markdown 代码块。"
            "JSON 结构：{\"markdown\":\"完整 Markdown 内容\",\"source_notes\":[\"来源使用说明\"]}。"
        )

        payload = {
            "title": chosen_title,
            "output_mode": blog_mode,
            "output_mode_rule": _blog_output_mode_rule(blog_mode),
            "style": blog_style,
            "style_rule": _blog_style_rule(blog_style),
            "channel_position": channel_position,
            "target_audience": target_audience,
            "user_idea_and_focus": str(user_idea or "").strip(),
            "user_reference_material_and_url_context": reference_context,
            "realtime_search_grounding_sources": realtime_context,
            "strict_grounding_required": bool(require_sources),
            "required_markdown_sections": [
                "标题/主题",
                "一句话定位",
                "资料依据摘要",
                "核心观点/主线",
                "正文或口播结构",
                "可引用事实与对应来源",
                "需要人工核实的点",
                "参考来源列表"
            ]
        }

        obj = None
        for attempt in range(1, 4):
            try:
                obj = call_chat_llm_json(title_llm_url, title_llm_key, title_llm_model, sys_prompt, payload, title_llm_provider, timeout=180)
                logs.append(f"🧠 博客/文案生成成功，第 {attempt}/3 次请求。")
                break
            except Exception as e:
                logs.append(f"⚠️ 博客/文案生成第 {attempt}/3 次失败：{_short_error_text(e)}")
                time.sleep(min(2 * attempt, 6))

        if not isinstance(obj, dict):
            return "\n".join(logs + ["❌ 模型没有返回有效 JSON。"]), "", None

        markdown = str(obj.get("markdown") or obj.get("content") or obj.get("text") or "").strip()
        if not markdown:
            return "\n".join(logs + ["❌ 模型没有返回有效 Markdown 内容。"]), "", None

        notes = obj.get("source_notes") or []
        if isinstance(notes, list) and notes:
            markdown += "\n\n---\n\n## 来源使用说明\n" + "\n".join(f"- {str(x)}" for x in notes[:8])

        ts = time.strftime('%Y%m%d_%H%M%S')
        out_path = os.path.join(RUNTIME_DIR, f'youtube_blog_copy_{ts}.md')
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(markdown.strip() + "\n")
        logs.append(f"✅ 博客/文案已生成并保存: {out_path}")
        return "\n".join(logs), markdown.strip() + "\n", out_path
    except Exception as e:
        return f"❌ 生成博客/文案失败: {str(e)}", "", None


# ================= UI 界面挂载 =================


IMAGE_API_MODE_CHOICES = [
    "Responses image tool",
    "Images generations"
]


def normalize_image_api_mode(image_api_mode):
    mode = str(image_api_mode or '').strip()
    if mode.startswith('Images') or 'generations' in mode.lower():
        return "Images generations"
    return "Responses image tool"


def normalize_image_api_url(raw_url, image_api_mode="Responses image tool"):
    """把中转站地址/基础地址规范化成对应图片生成接口。"""
    mode = normalize_image_api_mode(image_api_mode)
    url = ensure_url_scheme((raw_url or 'https://api.openai.com').strip())
    parsed = urlparse(url)
    path = (parsed.path or '').rstrip('/')
    low = path.lower()

    if mode == "Responses image tool":
        if low.endswith('/v1/responses') or low.endswith('/responses'):
            final_path = path
        elif low.endswith('/v1/images/generations'):
            final_path = path[:-len('/images/generations')] + '/responses'
        elif low.endswith('/images/generations'):
            final_path = path[:-len('/images/generations')] + '/responses'
        elif low.endswith('/v1/chat/completions'):
            final_path = path[:-len('/chat/completions')] + '/responses'
        elif low.endswith('/chat/completions'):
            final_path = path[:-len('/chat/completions')] + '/responses'
        elif low.endswith('/v1'):
            final_path = path + '/responses'
        elif not path:
            final_path = '/v1/responses'
        else:
            final_path = path + '/v1/responses'
    else:
        if low.endswith('/v1/images/generations') or low.endswith('/images/generations'):
            final_path = path
        elif low.endswith('/v1/responses'):
            final_path = path[:-len('/responses')] + '/images/generations'
        elif low.endswith('/responses'):
            final_path = path[:-len('/responses')] + '/images/generations'
        elif low.endswith('/v1/chat/completions'):
            final_path = path[:-len('/chat/completions')] + '/images/generations'
        elif low.endswith('/chat/completions'):
            final_path = path[:-len('/chat/completions')] + '/images/generations'
        elif low.endswith('/v1'):
            final_path = path + '/images/generations'
        elif not path:
            final_path = '/v1/images/generations'
        else:
            final_path = path + '/v1/images/generations'

    return urlunparse(parsed._replace(path=final_path, params='', query='', fragment=''))


def image_url_preview_text(image_api_mode, image_url, image_response_model='gpt-5.5', image_model='gpt-image-2'):
    mode = normalize_image_api_mode(image_api_mode)
    final_url = normalize_image_api_url(image_url, mode)
    mode_note = (
        '使用 `/v1/responses` + `image_generation` tool；顶层 model 应填写可调用工具的文本主模型。'
        if mode == "Responses image tool"
        else '使用传统 `/v1/images/generations` 请求体。'
    )
    model_line = (
        f'\n\nResponses 主模型：`{image_response_model or "gpt-5.5"}`\n\n图片工具/别名：`{image_model or "gpt-image-2"}`'
        if mode == "Responses image tool"
        else f'\n\n图片模型：`{image_model or "gpt-image-2"}`'
    )
    return (
        f'小提示：图片接口模式：**{mode}**。{mode_note}'
        f'\n\n实际请求接口会是：`{final_url}`'
        f'{model_line}'
    )


def save_image_config(image_api_mode, image_url, image_response_model, image_model, image_key):
    try:
        mode = normalize_image_api_mode(image_api_mode)
        cfg = load_config()
        cfg.update({
            'image_api_mode': mode,
            'image_url': image_url,
            'image_response_model': image_response_model,
            'image_model': image_model,
            'image_key': image_key,
        })
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        final_url = normalize_image_api_url(image_url, mode)
        return (
            '✅ 图片模型配置已永久保存！\n\n'
            f'图片接口模式：`{mode}`\n\n'
            f'实际请求接口：`{final_url}`\n\n'
            f'Responses 主模型：`{image_response_model}`\n\n'
            f'图片模型/别名：`{image_model}`'
        )
    except Exception as e:
        return f'❌ 保存失败: {e}'


def save_cover_llm_config(cover_llm_url, cover_llm_provider, cover_llm_model, cover_llm_key):
    try:
        cfg = load_config()
        provider, final_url = resolve_llm_endpoint(cover_llm_url, cover_llm_model, cover_llm_provider)
        cfg.update({
            "cover_llm_url": cover_llm_url,
            "cover_llm_provider": cover_llm_provider,
            "cover_llm_model": cover_llm_model,
            "cover_llm_key": cover_llm_key,
        })
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return (
            "✅ 封面提示词 LLM 配置已永久保存！\n\n"
            f"识别协议：`{provider}`\n实际请求接口：`{final_url}`\n"
            f"模型：`{cover_llm_model}`"
        )
    except Exception as e:
        return f"❌ 保存失败: {e}"


def _thumbnail_style_hint(style_name):
    mapping = {
        'YouTube 爆款': 'high click-through Chinese YouTube thumbnail, bold composition, strong contrast, dramatic but clean',
        '专业教程': 'professional tutorial thumbnail, clean, trustworthy, tech-education style',
        '科技评测': 'modern tech review thumbnail, sleek, premium, gadget and workflow feel',
        '口播分享': 'creator talking-head thumbnail, warm, friendly, social-media style',
        '极简高级': 'minimal premium thumbnail, elegant, simple, cinematic and refined',
    }
    return mapping.get(style_name, mapping['YouTube 爆款'])


def _cover_topic_title(srt_path, video_title, fallback_headline=''):
    title = str(video_title or '').strip()
    if title:
        return title
    headline = str(fallback_headline or '').strip()
    if headline:
        return headline
    return _infer_cover_headline_from_path(srt_path)


def _cover_aspect_size(ratio):
    ratio = str(ratio or '16:9')
    if ratio == '1:1':
        return '1024x1024'
    if ratio == '9:16':
        return '1024x1536'
    return '1536x1024'


def _shorten_text_for_cover(text, max_len=18):
    t = re.sub(r'\s+', '', str(text or ''))
    t = re.sub(r'["“”‘’`]+', '', t)
    t = re.sub(r'[_\-]+', ' ', t).strip()
    if len(t) > max_len:
        t = t[:max_len]
    return t


def _infer_cover_headline_from_path(srt_path):
    base = os.path.splitext(os.path.basename(str(srt_path or '')))[0]
    base = re.sub(r'_YouTube简介$|_AI_EXPORT$|_EXPORT$|_ALTERED$', '', base)
    base = re.sub(r'[._-]+', ' ', base).strip()
    return _shorten_text_for_cover(base or '视频重点', max_len=16) or '视频重点'


def _build_cover_prompt_fallback(srt_path, video_title, manual_headline, manual_subtitle, style, extra_notes, aspect_ratio):
    entries = parse_srt_entries(srt_path) if srt_path and os.path.exists(srt_path) else []
    windows = build_transcript_windows(entries, window_sec=40.0, max_window_chars=160)
    transcript_lines = []
    for w in windows[:8]:
        transcript_lines.append(f'[{format_youtube_time(w["start"])}] {w["text"]}')
    transcript_hint = '\n'.join(transcript_lines)
    topic_title = _cover_topic_title(srt_path, video_title, manual_headline)
    headline = _shorten_text_for_cover(manual_headline or topic_title, 16)
    subtitle = _shorten_text_for_cover(manual_subtitle, 18)
    style_hint = _thumbnail_style_hint(style)
    prompt = (
        f'Create a polished Chinese YouTube thumbnail for a technology channel in {style_hint}. '
        f'The canvas should feel like a {aspect_ratio} cover / thumbnail. '
        f'Primary video title and main topic: "{topic_title}". '
        'Use this title as the primary source of meaning; the transcript/SRT is only secondary reference. '
        f'Use one clear visual focus, strong hierarchy, and clean composition. '
        f'The main large Chinese headline text must be: "{headline}". '
    )
    if subtitle:
        prompt += f'Add a smaller supporting Chinese subtitle: "{subtitle}". '
    prompt += (
        'Minimal, premium, modern tech-channel style, clean atmosphere, simple but powerful. '
        'Keep all text short, bold, and highly readable. Do not add dense small text. '
        'No watermark, no stock photo look, no random English words, no logo clutter. '
        'Use expressive imagery that matches the video title first.\n\n'
    )
    if transcript_hint:
        prompt += f'Transcript reference, secondary only:\n{transcript_hint}\n\n'
    if extra_notes:
        prompt += f'Additional user requirements: {extra_notes}\n'
    return headline, subtitle, prompt


def _compact_transcript_for_cover(entries, max_chars=2800):
    """把 SRT 压缩成非常短的封面分析材料，避免中转站 502/520。"""
    if not entries:
        return ""
    # 均匀抽样，避免只拿开头导致封面主题跑偏。
    total = len(entries)
    if total <= 40:
        selected = entries
    else:
        step = max(1, total // 40)
        selected = entries[::step][:40]
    lines = []
    for e in selected:
        txt = re.sub(r'\s+', ' ', str(e.get('text', '')).strip())
        if not txt:
            continue
        if len(txt) > 42:
            txt = txt[:42] + '…'
        lines.append(f"[{format_youtube_time(e.get('start', 0))}] {txt}")
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n…"
    return out


def _short_error_text(err, max_len=360):
    msg = str(err or '')
    # Cloudflare 502/520 会返回整页 HTML，这里只保留关键信息，避免日志爆炸。
    m = re.search(r'HTTP\s+(\d+)', msg)
    if m:
        code = m.group(1)
        if code in ('502', '520', '524', '503', '504', '429'):
            return f'LLM 接口返回 HTTP {code}，通常是中转站/上游模型临时超时或请求体偏大。'
    msg = re.sub(r'<[^>]+>', ' ', msg)
    msg = re.sub(r'\s+', ' ', msg).strip()
    return msg[:max_len]


def _compose_cover_generation_prompt(image_prompt, video_title, headline, subtitle, extra_notes=''):
    full = str(image_prompt or '').strip()
    topic_title = str(video_title or '').strip()
    headline = str(headline or '').strip()
    subtitle = str(subtitle or '').strip()
    extra_notes = str(extra_notes or '').strip()

    if topic_title and topic_title not in full:
        full += f'\nPrimary YouTube video title and semantic anchor: "{topic_title}".'
    if topic_title and 'video title is the primary source' not in full.lower():
        full += '\nThe video title is the primary source of meaning; SRT/transcript content is only secondary context and must not override the title.'
    if headline and headline not in full:
        full += f'\nMain large Chinese headline text must be exactly: "{headline}".'
    if subtitle and subtitle not in full:
        full += f'\nSmall supporting Chinese subtitle: "{subtitle}".'
    if 'high-quality youtube thumbnail' not in full.lower():
        full += (
            '\nMake it look like a high-quality YouTube thumbnail for a technology channel: minimal, premium, modern, '
            'one clear visual focus, strong contrast, large readable Chinese typography, clean layout, no watermark, '
            'no tiny paragraphs, no logo clutter, no random English words.'
        )
    if extra_notes and extra_notes not in full:
        full += f'\nAdditional user notes: {extra_notes}'
    return full.strip()


def _cover_candidate_label(idx, candidate):
    headline = str(candidate.get('headline') or '').strip() or f'方案{idx}'
    subtitle = str(candidate.get('subtitle') or '').strip()
    label = f'方案{idx}: {headline}'
    if subtitle:
        label += f' / {subtitle}'
    return label[:90]


def _normalize_cover_prompt_candidates(obj, fallback_headline, fallback_subtitle, fallback_prompt,
                                       video_title='', extra_notes=''):
    raw_candidates = []
    if isinstance(obj, list):
        raw_candidates = obj
    elif isinstance(obj, dict):
        raw_candidates = (
            obj.get('candidates')
            or obj.get('options')
            or obj.get('plans')
            or obj.get('prompts')
            or []
        )
        if isinstance(raw_candidates, dict):
            raw_candidates = [raw_candidates]
        if not raw_candidates and (obj.get('image_prompt') or obj.get('prompt') or obj.get('final_prompt')):
            raw_candidates = [obj]

    candidates = []
    for item in raw_candidates:
        if not isinstance(item, dict):
            continue
        prompt = str(
            item.get('image_prompt')
            or item.get('prompt')
            or item.get('final_prompt')
            or ''
        ).strip()
        if not prompt:
            continue
        headline = _shorten_text_for_cover(
            item.get('headline') or item.get('title_text') or item.get('cover_text') or fallback_headline,
            16
        )
        subtitle = _shorten_text_for_cover(
            item.get('subtitle') or item.get('subheading') or fallback_subtitle,
            18
        )
        if len(prompt) > 1600:
            prompt = prompt[:1600]
        prompt = _compose_cover_generation_prompt(prompt, video_title, headline, subtitle, extra_notes)
        candidates.append({
            'headline': headline,
            'subtitle': subtitle,
            'image_prompt': prompt,
        })

    if not candidates:
        candidates = [{
            'headline': fallback_headline,
            'subtitle': fallback_subtitle,
            'image_prompt': _compose_cover_generation_prompt(
                fallback_prompt, video_title, fallback_headline, fallback_subtitle, extra_notes
            ),
        }]

    normalized = []
    for idx, candidate in enumerate(candidates[:5], start=1):
        label = _cover_candidate_label(idx, candidate)
        candidate = {**candidate, 'label': label}
        normalized.append(candidate)
    return normalized


def _cover_candidate_outputs(logs, candidates):
    labels = [c.get('label') for c in candidates if c.get('label')]
    first = candidates[0] if candidates else {'headline': '', 'subtitle': '', 'image_prompt': ''}
    return (
        '\n'.join(logs),
        gr.update(choices=labels, value=labels[0] if labels else None),
        candidates,
        first.get('headline', ''),
        first.get('subtitle', ''),
        first.get('image_prompt', '')
    )


def select_cover_prompt_candidate(choice, candidates):
    try:
        if isinstance(candidates, str):
            candidates = json.loads(candidates)
        for candidate in candidates or []:
            if candidate.get('label') == choice:
                return (
                    candidate.get('headline', ''),
                    candidate.get('subtitle', ''),
                    candidate.get('image_prompt', '')
                )
        if candidates:
            first = candidates[0]
            return first.get('headline', ''), first.get('subtitle', ''), first.get('image_prompt', '')
    except Exception:
        pass
    return gr.update(), gr.update(), gr.update()


def draft_cover_plan_from_srt(srt_path, video_title, manual_headline, manual_subtitle, style, extra_notes, aspect_ratio,
                              use_llm, llm_url, llm_key, llm_model, llm_provider='自动识别'):
    logs = []
    try:
        if not srt_path or not os.path.exists(srt_path):
            return '❌ 请先选择一个存在的 SRT 文件。', gr.update(choices=[], value=None), [], '', '', ''

        logs.append(f'📄 已读取 SRT: {srt_path}')
        topic_title = _cover_topic_title(srt_path, video_title, manual_headline)
        logs.append(f'🎯 主依据标题: {topic_title}')
        logs.append('🧭 策略: 视频标题是主依据；全文 SRT 只作为背景参考，不覆盖标题方向。')
        fallback_headline, fallback_subtitle, fallback_prompt = _build_cover_prompt_fallback(
            srt_path, topic_title, manual_headline, manual_subtitle, style, extra_notes, aspect_ratio
        )

        if not use_llm:
            logs.append('ℹ️ 未启用对话大模型分析，已使用内置规则生成封面文案与提示词。')
            candidates = _normalize_cover_prompt_candidates(
                None, fallback_headline, fallback_subtitle, fallback_prompt, topic_title, extra_notes
            )
            return _cover_candidate_outputs(logs, candidates)

        if not (llm_url and llm_key and llm_model):
            logs.append('⚠️ 对话大模型配置不完整，已回退内置规则生成封面文案与提示词。')
            candidates = _normalize_cover_prompt_candidates(
                None, fallback_headline, fallback_subtitle, fallback_prompt, topic_title, extra_notes
            )
            return _cover_candidate_outputs(logs, candidates)

        entries = parse_srt_entries(srt_path)
        transcript_text = _compact_transcript_for_cover(entries, max_chars=2600)
        logs.append(f'🧩 已压缩 SRT 参考内容：{len(transcript_text)} 字符。')

        sys_prompt = (
            '你是资深中文视频封面策划、YouTube 运营和图片生成提示词工程师。'
            '用户会提供一个视频标题，这是封面创意的最高优先级依据；SRT/字幕只作为理解背景和避免跑题的辅助参考，不能覆盖标题方向。'
            '请模拟“用户给出标题后，大模型给出几个科技频道风格封面方案”的流程，生成 3 个可供挑选的图片提示词候选。'
            '必须只返回 JSON，不要解释，不要 markdown。'
            'JSON 结构：'
            '{"candidates":[{"headline":"封面大字","subtitle":"可选副标题","image_prompt":"给图片模型的最终英文/中英混合提示词"}]}'
            '要求：每个 headline 2-10 个汉字，适合做封面大字，不要照抄过长标题；subtitle 可留空或 4-14 个汉字；'
            'image_prompt 控制在 900 字以内，要描述画面主体、构图、科技频道风格、字体层级、颜色和留白。'
            '整体风格：YouTube 可用、科技频道、简约大气、专业高级、信息清晰。'
            '不要要求复杂小字，不要随机英文词，不要水印，不要 logo 堆叠，不要让字幕内容抢过视频标题。'
        )
        payload = {
            'style': style,
            'aspect_ratio': aspect_ratio,
            'video_title_primary': topic_title,
            'manual_headline_optional': manual_headline,
            'manual_subtitle_optional': manual_subtitle,
            'extra_notes': extra_notes,
            'transcript_excerpt_secondary_reference_only': transcript_text,
        }

        last_err = None
        obj = None
        # 502/520 多半是中转站瞬时异常或请求体压力，短请求也重试两次。
        for attempt in range(1, 4):
            try:
                obj = call_chat_llm_json(llm_url, llm_key, llm_model, sys_prompt, payload, llm_provider, timeout=90)
                logs.append(f'🧠 对话大模型封面分析成功，第 {attempt}/3 次请求。')
                break
            except Exception as e:
                last_err = e
                logs.append(f'⚠️ 封面文案分析第 {attempt}/3 次失败：{_short_error_text(e)}')
                time.sleep(min(2 * attempt, 6))

        if not isinstance(obj, dict):
            logs.append('⚠️ 对话大模型分析未成功，已回退内置规则生成封面文案与提示词。')
            candidates = _normalize_cover_prompt_candidates(
                None, fallback_headline, fallback_subtitle, fallback_prompt, topic_title, extra_notes
            )
            return _cover_candidate_outputs(logs, candidates)

        candidates = _normalize_cover_prompt_candidates(
            obj, fallback_headline, fallback_subtitle, fallback_prompt, topic_title, extra_notes
        )
        logs.append(f'✅ 已生成 {len(candidates)} 个可审核的提示词候选。请选择一个，必要时手动编辑，再点击生成封面。')
        return _cover_candidate_outputs(logs, candidates)
    except Exception as e:
        logs.append(f'⚠️ 对话大模型分析失败，已回退内置规则：{_short_error_text(e)}')
        topic_title = _cover_topic_title(srt_path, video_title, manual_headline)
        h, s, p = _build_cover_prompt_fallback(srt_path, topic_title, manual_headline, manual_subtitle, style, extra_notes, aspect_ratio)
        candidates = _normalize_cover_prompt_candidates(None, h, s, p, topic_title, extra_notes)
        return _cover_candidate_outputs(logs, candidates)


def refine_cover_prompt_with_llm(srt_path, video_title, headline, subtitle, image_prompt, style, extra_notes,
                                 revision_notes, aspect_ratio, use_llm, llm_url, llm_key, llm_model,
                                 llm_provider='自动识别'):
    logs = []
    try:
        if not image_prompt or not str(image_prompt).strip():
            return '❌ 请先生成或填写当前图片提示词，再输入改进意见。', gr.update(), [], headline, subtitle, image_prompt
        if not revision_notes or not str(revision_notes).strip():
            return '❌ 请先在“改进意见”里写清楚想改什么。', gr.update(), [], headline, subtitle, image_prompt
        if not use_llm:
            return '❌ 改进提示词需要启用对话大模型。请勾选“用对话大模型生成/改进提示词”。', gr.update(), [], headline, subtitle, image_prompt
        if not (llm_url and llm_key and llm_model):
            return '❌ 对话大模型配置不完整，无法根据改进意见重写提示词。', gr.update(), [], headline, subtitle, image_prompt

        topic_title = _cover_topic_title(srt_path, video_title, headline)
        transcript_text = ''
        if srt_path and os.path.exists(srt_path):
            transcript_text = _compact_transcript_for_cover(parse_srt_entries(srt_path), max_chars=1600)

        logs.extend([
            f'🎯 主依据标题: {topic_title}',
            '🔁 正在根据你的改进意见重写图片提示词；不会自动生图。',
            '🧭 策略: 标题仍然优先，SRT 只作为辅助参考。',
        ])

        sys_prompt = (
            '你是资深图片生成提示词工程师。请根据用户的改进意见，重写当前 YouTube 科技频道封面图片提示词。'
            '视频标题是主依据；SRT/字幕只作为辅助参考，不能覆盖标题方向。'
            '必须只返回 JSON，不要解释，不要 markdown。'
            'JSON 结构：{"headline":"封面大字","subtitle":"可选副标题","image_prompt":"重写后的最终图片提示词"}。'
            '要求：保留适合 YouTube 科技频道的简约大气风格；标题文字短、醒目、可读；'
            'image_prompt 要能直接发给图片模型，描述主体、构图、风格、字体、颜色和限制。'
        )
        payload = {
            'video_title_primary': topic_title,
            'style': style,
            'aspect_ratio': aspect_ratio,
            'current_headline': headline,
            'current_subtitle': subtitle,
            'current_image_prompt': image_prompt,
            'extra_notes': extra_notes,
            'user_revision_notes': revision_notes,
            'transcript_excerpt_secondary_reference_only': transcript_text,
        }

        obj = call_chat_llm_json(llm_url, llm_key, llm_model, sys_prompt, payload, llm_provider, timeout=120)
        if not isinstance(obj, dict):
            raise RuntimeError('模型返回不是 JSON 对象')

        new_headline = _shorten_text_for_cover(obj.get('headline') or headline, 16)
        new_subtitle = _shorten_text_for_cover(obj.get('subtitle') or subtitle, 18)
        new_prompt = str(obj.get('image_prompt') or '').strip()
        if not new_prompt:
            raise RuntimeError('模型没有返回 image_prompt')
        if len(new_prompt) > 1800:
            new_prompt = new_prompt[:1800]
        new_prompt = _compose_cover_generation_prompt(new_prompt, topic_title, new_headline, new_subtitle, extra_notes)

        candidates = [{
            'label': _cover_candidate_label(1, {
                'headline': new_headline,
                'subtitle': new_subtitle,
            }),
            'headline': new_headline,
            'subtitle': new_subtitle,
            'image_prompt': new_prompt,
        }]
        logs.append('✅ 改进提示词已生成。请审核/手动微调后，再点击“确认提示词并生成封面”。')
        return _cover_candidate_outputs(logs, candidates)
    except Exception as e:
        logs.append(f'❌ 改进提示词失败：{_short_error_text(e)}')
        return '\n'.join(logs), gr.update(), [], headline, subtitle, image_prompt


def _decode_image_base64_value(value):
    raw = str(value or '').strip()
    if not raw or len(raw) < 120:
        return None
    ext = 'png'
    if raw.startswith('data:image/'):
        header, _, payload = raw.partition(',')
        m = re.search(r'data:image/([a-zA-Z0-9.+-]+);base64', header)
        if m:
            ext = 'jpg' if m.group(1).lower() in ('jpeg', 'jpg') else m.group(1).lower()
        raw = payload.strip()
    raw = re.sub(r'\s+', '', raw)
    try:
        data = base64.b64decode(raw)
    except Exception:
        return None
    if len(data) < 80:
        return None
    if data.startswith(b'\x89PNG'):
        ext = 'png'
    elif data.startswith(b'\xff\xd8'):
        ext = 'jpg'
    elif data.startswith(b'RIFF') and b'WEBP' in data[:16]:
        ext = 'webp'
    return data, ext


def _fetch_image_url_bytes(url, api_key=None):
    r = requests.get(url, timeout=180, headers={'Authorization': f'Bearer {api_key}'} if api_key else None)
    r.raise_for_status()
    ctype = (r.headers.get('Content-Type') or '').lower()
    ext = 'png'
    if 'jpeg' in ctype or 'jpg' in ctype:
        ext = 'jpg'
    elif 'webp' in ctype:
        ext = 'webp'
    return r.content, ext


def _extract_one_image_item_bytes(item, api_key=None):
    if not isinstance(item, dict):
        raise ValueError('图片接口 data 条目不是对象')
    for key in ('b64_json', 'b64', 'base64', 'image_base64'):
        decoded = _decode_image_base64_value(item.get(key))
        if decoded:
            return decoded
    url = item.get('url') or item.get('image_url')
    if url:
        if str(url).startswith('data:image/'):
            decoded = _decode_image_base64_value(url)
            if decoded:
                return decoded
        return _fetch_image_url_bytes(url, api_key)
    raise ValueError('图片接口条目里没有 b64 或 url')


def _extract_all_image_bytes_from_response(obj, api_key=None):
    images = []
    seen = set()
    b64_keys = {'b64_json', 'b64', 'base64', 'image_base64', 'result', 'image'}
    url_keys = {'url', 'image_url'}

    def add_image(image_tuple, source_key=''):
        if not image_tuple:
            return
        data, ext = image_tuple
        marker = (len(data), data[:24])
        if marker not in seen:
            seen.add(marker)
            images.append((data, ext))

    def walk(node, parent_key=''):
        if isinstance(node, dict):
            try:
                add_image(_extract_one_image_item_bytes(node, api_key), parent_key)
            except Exception:
                pass
            for key, value in node.items():
                key_l = str(key).lower()
                if isinstance(value, str):
                    if key_l in b64_keys:
                        add_image(_decode_image_base64_value(value), key_l)
                    elif key_l in url_keys and value:
                        if value.startswith('data:image/'):
                            add_image(_decode_image_base64_value(value), key_l)
                        elif value.startswith('http://') or value.startswith('https://'):
                            try:
                                add_image(_fetch_image_url_bytes(value, api_key), key_l)
                            except Exception:
                                pass
                else:
                    walk(value, key_l)
        elif isinstance(node, list):
            for item in node:
                walk(item, parent_key)

    walk(obj)
    if images:
        return images
    raise ValueError(f'图片接口返回里没有可用图片数据：{str(obj)[:400]}')


def _extract_image_bytes_from_response(obj, api_key=None):
    return _extract_all_image_bytes_from_response(obj, api_key)[0]


def _image_http_error(resp, final_url, mode, response_model='', image_model=''):
    text = resp.text[:1600]
    compact = _compact_error_text(text, max_len=1100)
    extra = ''
    if resp.status_code == 403 and 'Image generation is not enabled for this group' in text:
        extra = (
            '\n\n诊断：请求已经到达中转站，但当前 API Key 所属的 group 没有开启图片生成权限。'
            '中转站后台的“账号测试/OAuth 上游测试”成功，不等于这个 API Key/group 对外调用也有权限。'
            '请在中转站检查该 Key 绑定的用户组、模型映射、图片生成权限/倍率/渠道，或换一个已开启图片生成的 Key。'
        )
    if mode == "Responses image tool":
        extra += (
            '\n\nResponses 模式提醒：顶层 model 应该是可调用 image_generation 工具的文本主模型'
            f'（当前：`{response_model}`），图片模型/别名只作为记录或中转站映射参考（当前：`{image_model}`）。'
        )
    return (
        f'图片模型请求失败 HTTP {resp.status_code}: {compact}\n'
        f'接口模式: {mode}\n实际请求接口: {final_url}'
        f'{extra}'
    )


def _request_image_generation(image_api_mode, image_url, image_response_model, image_model, image_key, full_prompt, size, image_count=1):
    mode = normalize_image_api_mode(image_api_mode)
    final_url = normalize_image_api_url(image_url, mode)
    headers = {
        'Authorization': f'Bearer {image_key}',
        'Content-Type': 'application/json',
    }
    image_count = max(1, min(int(image_count or 1), 4))

    if mode == "Images generations":
        payload = {
            'model': image_model,
            'prompt': full_prompt,
            'size': size,
            'n': image_count,
        }
        resp = requests.post(final_url, headers=headers, json=payload, timeout=300)
        if resp.status_code >= 400:
            raise RuntimeError(_image_http_error(resp, final_url, mode, image_response_model, image_model))
        return _extract_all_image_bytes_from_response(resp.json(), image_key), final_url, mode

    collected = []
    response_model = (image_response_model or '').strip() or 'gpt-5.5'
    for idx in range(1, image_count + 1):
        prompt = full_prompt
        if image_count > 1:
            prompt += f'\nCreate variant {idx} of {image_count}; keep the same headline and requirements, but vary composition or visual focus slightly.'
        payload = {
            'model': response_model,
            'input': prompt,
            'tools': [
                {
                    'type': 'image_generation',
                    'size': size,
                    'action': 'generate',
                }
            ],
            'tool_choice': {'type': 'image_generation'},
        }
        resp = requests.post(final_url, headers=headers, json=payload, timeout=300)
        if resp.status_code >= 400:
            raise RuntimeError(_image_http_error(resp, final_url, mode, response_model, image_model))
        collected.extend(_extract_all_image_bytes_from_response(resp.json(), image_key))
        if len(collected) >= image_count:
            break
    return collected[:image_count], final_url, mode


def test_image_connectivity(image_api_mode, image_url, image_response_model, image_model, image_key):
    if not image_url or not image_key:
        return "❌ 请先填写图片接口模式、API 地址和 API Key。"
    if normalize_image_api_mode(image_api_mode) == "Responses image tool" and not image_response_model:
        return "❌ Responses image tool 模式请填写 Responses 主模型，例如 gpt-5.5 / gpt-5。"
    if normalize_image_api_mode(image_api_mode) == "Images generations" and not image_model:
        return "❌ Images generations 模式请填写图片模型名称，例如 gpt-image-2。"
    prompt = (
        "A cute orange cat astronaut sticker, kawaii style, full-body cat in a white spacesuit with helmet, "
        "small floating paws, expressive big eyes, cheerful smile, clean pastel background with soft gradient and subtle stars, "
        "sticker design with crisp outline, centered composition, high contrast, no text"
    )
    try:
        started = time.time()
        images, final_url, mode = _request_image_generation(
            image_api_mode=image_api_mode,
            image_url=image_url,
            image_response_model=image_response_model,
            image_model=image_model,
            image_key=image_key,
            full_prompt=prompt,
            size='1024x1024',
            image_count=1,
        )
        elapsed = time.time() - started
        return (
            "✅ 图片接口测试成功！\n\n"
            f"接口模式：`{mode}`\n\n"
            f"实际请求接口：`{final_url}`\n\n"
            f"Responses 主模型：`{image_response_model or ''}`\n\n"
            f"图片模型/别名：`{image_model or ''}`\n\n"
            f"已解析到图片：`{len(images)}` 张\n\n"
            f"耗时：`{elapsed:.1f}s`"
        )
    except Exception as e:
        return f"❌ 图片接口测试失败：{_short_error_text(e, max_len=900)}"


def generate_thumbnail_image(srt_path, video_title, headline, subtitle, image_prompt, style, extra_notes, aspect_ratio,
                             image_count, image_api_mode, image_url, image_response_model, image_model, image_key):
    logs = []
    try:
        if not srt_path or not os.path.exists(srt_path):
            return '❌ 请先选择一个存在的 SRT 文件。', [], None, None, image_prompt
        if not image_key:
            return '❌ 请输入图片模型 API Key。', [], None, None, image_prompt
        try:
            image_count = int(float(image_count or 1))
        except Exception:
            image_count = 1
        image_count = max(1, min(image_count, 4))

        topic_title = _cover_topic_title(srt_path, video_title, headline)
        mode = normalize_image_api_mode(image_api_mode)
        final_url = normalize_image_api_url(image_url, mode)
        size = _cover_aspect_size(aspect_ratio)
        logs.extend([
            f'📄 参考 SRT: {srt_path}',
            f'🎯 主依据标题: {topic_title}',
            f'🧭 图片接口模式: {mode}',
            f'🤖 Responses 主模型: {image_response_model or ""}',
            f'🖼️ 图片模型: {image_model}',
            f'🔗 实际请求接口: {final_url}',
            f'📐 请求尺寸: {size}（对应 {aspect_ratio}）',
            f'🧪 本次生成候选图: {image_count} 张',
        ])

        if not image_prompt or not str(image_prompt).strip():
            auto_headline, auto_subtitle, auto_prompt = _build_cover_prompt_fallback(
                srt_path, topic_title, headline, subtitle, style, extra_notes, aspect_ratio
            )
            if not headline:
                headline = auto_headline
            if not subtitle:
                subtitle = auto_subtitle
            image_prompt = auto_prompt
            logs.append('ℹ️ 未填写图片提示词，已自动回退为内置封面提示词。')

        full_prompt = _compose_cover_generation_prompt(image_prompt, topic_title, headline, subtitle, extra_notes)

        images, final_url, mode = _request_image_generation(
            image_api_mode=mode,
            image_url=image_url,
            image_response_model=image_response_model,
            image_model=image_model,
            image_key=image_key,
            full_prompt=full_prompt,
            size=size,
            image_count=image_count,
        )

        base = os.path.splitext(os.path.basename(srt_path))[0]
        out_dir = os.path.dirname(srt_path)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        out_paths = []
        for idx, (image_bytes, ext) in enumerate(images[:image_count], start=1):
            suffix = f'_{idx:02d}' if image_count > 1 else ''
            out_path = os.path.join(out_dir, f'{base}_封面_{stamp}{suffix}.{ext}')
            with open(out_path, 'wb') as f:
                f.write(image_bytes)
            out_paths.append(out_path)

        if not out_paths:
            raise RuntimeError('图片接口没有返回可保存的图片。')
        if len(out_paths) < image_count:
            logs.append(f'⚠️ 接口只返回了 {len(out_paths)} 张图片，少于请求的 {image_count} 张。')
        logs.append('✅ 封面已生成:')
        logs.extend([f'- {p}' for p in out_paths])
        return '\n'.join(logs), out_paths, out_paths[0], out_paths[0], full_prompt
    except Exception as e:
        return f'❌ 生成封面失败: {e}', [], None, None, image_prompt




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


# ================= 配置框刷新（demo.load） =================
# 以前所有配置框的 value 只在进程启动时用 api_config 快照填一次：在页面里改了模型名并保存，
# 虽然写进了 api_config.json，但刷新页面后 Gradio 发回的还是启动时的旧值，看起来就是「保存不生效」；
# 旧值还会被其他 tab 的保存按钮写回磁盘。这里注册 demo.load，每次打开/刷新页面都从磁盘重读配置。
def _ui_config_refresh_pairs():
    """返回 [(组件, 磁盘最新配置值), ...]，顺序即 demo.load 的回填顺序。"""
    cfg = load_config()

    llm_url_v = cfg.get("llm_url", "https://api.openai.com")
    llm_provider_v = cfg.get("llm_provider", "自动识别")
    llm_model_v = cfg.get("llm_model", "gpt-5.5")
    llm_key_v = cfg.get("llm_key", "")
    llm_preview_v = llm_url_preview_text(llm_url_v, llm_model_v, llm_provider_v)
    llm_clip_batch_v = int(float(cfg.get("llm_clip_batch_size", 8) or 8))
    llm_srt_batch_v = int(float(cfg.get("llm_srt_batch_size", 6) or 6))

    asr_url_v = cfg.get("url", "https://api.groq.com/openai/v1/audio/transcriptions")
    asr_model_v = cfg.get("model", "whisper-large-v3")
    asr_key_v = cfg.get("key", "")

    title_llm_url_v = cfg.get("title_llm_url") or cfg.get("cover_llm_url") or llm_url_v
    title_llm_provider_v = cfg.get("title_llm_provider") or cfg.get("cover_llm_provider") or llm_provider_v
    title_llm_model_v = cfg.get("title_llm_model") or cfg.get("cover_llm_model") or llm_model_v
    title_llm_key_v = cfg.get("title_llm_key") or cfg.get("cover_llm_key") or llm_key_v
    title_llm_preview_v = llm_url_preview_text(title_llm_url_v, title_llm_model_v, title_llm_provider_v)

    ts_provider_v = cfg.get("title_search_provider", "关闭")
    ts_url_v = cfg.get("title_search_url", "")
    ts_scope_v = cfg.get("title_search_scope", "YouTube + 全网")
    ts_max_v = int(float(cfg.get("title_search_max_results", 6) or 6))
    ts_preview_v = title_search_preview_text(ts_provider_v, ts_url_v, ts_scope_v, ts_max_v)

    cover_llm_url_v = cfg.get("cover_llm_url") or llm_url_v
    cover_llm_provider_v = cfg.get("cover_llm_provider") or llm_provider_v
    cover_llm_model_v = cfg.get("cover_llm_model") or llm_model_v
    cover_llm_key_v = cfg.get("cover_llm_key") or llm_key_v
    cover_llm_preview_v = llm_url_preview_text(cover_llm_url_v, cover_llm_model_v, cover_llm_provider_v)

    img_mode_v = cfg.get("image_api_mode", "Responses image tool")
    img_resp_model_v = cfg.get("image_response_model", "gpt-5.5")
    img_url_v = cfg.get("image_url", llm_url_v)
    img_model_v = cfg.get("image_model", "gpt-image-2")
    img_key_v = cfg.get("image_key", llm_key_v)
    img_preview_v = image_url_preview_text(img_mode_v, img_url_v, img_resp_model_v, img_model_v)

    return [
        # --- AI Engine：对话大模型 ---
        (llm_url, llm_url_v),
        (llm_provider, llm_provider_v),
        (llm_model, llm_model_v),
        (llm_key, llm_key_v),
        (llm_url_preview, llm_preview_v),
        (llm_clip_batch_size, llm_clip_batch_v),
        (llm_srt_batch_size, llm_srt_batch_v),
        # --- AI Engine：API 字幕配置中心 ---
        (api_url, asr_url_v),
        (api_model, asr_model_v),
        (api_key, asr_key_v),
        # --- 独立字幕：ASR API ---
        (srt_api_url, asr_url_v),
        (srt_api_model, asr_model_v),
        (srt_api_key, asr_key_v),
        # --- 独立字幕：字幕优化 LLM（共用 llm_*） ---
        (srt_llm_batch_size, llm_srt_batch_v),
        (srt_llm_url, llm_url_v),
        (srt_llm_provider, llm_provider_v),
        (srt_llm_model, llm_model_v),
        (srt_llm_key, llm_key_v),
        (srt_llm_url_preview, llm_preview_v),
        # --- 视频标题：实时搜索 ---
        (title_enable_realtime_search, ts_provider_v != "关闭"),
        (title_search_provider, ts_provider_v),
        (title_search_scope, ts_scope_v),
        (title_search_max_results, ts_max_v),
        (title_search_url, ts_url_v),
        (title_search_key, cfg.get("title_search_key", "")),
        (title_search_preview, ts_preview_v),
        # --- 视频标题：标题生成 LLM ---
        (title_llm_url, title_llm_url_v),
        (title_llm_provider, title_llm_provider_v),
        (title_llm_model, title_llm_model_v),
        (title_llm_key, title_llm_key_v),
        (title_llm_url_preview, title_llm_preview_v),
        # --- 成品视频简介/章节 LLM（共用 llm_*） ---
        (yt_llm_url, llm_url_v),
        (yt_llm_provider, llm_provider_v),
        (yt_llm_model, llm_model_v),
        (yt_llm_key, llm_key_v),
        (yt_llm_url_preview, llm_preview_v),
        # --- 成品视频封面：提示词 LLM ---
        (cover_llm_url, cover_llm_url_v),
        (cover_llm_provider, cover_llm_provider_v),
        (cover_llm_model, cover_llm_model_v),
        (cover_llm_key, cover_llm_key_v),
        (cover_llm_url_preview, cover_llm_preview_v),
        # --- 成品视频封面：图片模型 ---
        (cover_img_api_mode, img_mode_v),
        (cover_img_response_model, img_resp_model_v),
        (cover_img_url, img_url_v),
        (cover_img_model, img_model_v),
        (cover_img_key, img_key_v),
        (cover_img_url_preview, img_preview_v),
    ]


def refresh_ui_config_fields():
    return [value for _, value in _ui_config_refresh_pairs()]




api_config = load_config()

with gr.Blocks(title="Auto-Editor NAS 版") as demo:
    gr.Markdown("## ✂️ EIANUN - 全自动粗剪调度中心")

    with gr.Row():
        with gr.Column(scale=1):
            video_dropdown = gr.Dropdown(
                choices=get_video_list(),
                label="📂 1. 选择 /input 里的视频",
                value=get_video_list()[0] if get_video_list() else None
            )

            refresh_btn = gr.Button("🔄 刷新文件列表", size="sm")

            gr.Markdown("---")

            file_output = gr.File(label="⬇️ 下载区 (MP4 / XML / SRT / ZIP，文件自动写入 /output)")
            status_text = gr.Textbox(label="运行日志", lines=10, interactive=False)
            export_progress_html = gr.HTML(
                value=make_progress_html(0, "导出进度", "等待开始")
            )
            refresh_job_btn = gr.Button("🔄 刷新/恢复后台任务进度", size="sm")
            gr.Markdown("后台 AI 导出进度会写入本地 `/opt/auto-editor-web/runtime/autoeditor_current_job.json`，不会写入 NAS。现在已开启 5 秒自动轮询；自动轮询只刷新文字和进度条，不刷新大文件下载。MP4 直接写入 NAS，不再先写本地大视频文件。")
            progress_timer = gr.Timer(5, active=True)

        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.TabItem("Controls"):
                    with gr.Row():
                        margin_l = gr.Number(value=0.08, label="Margin Left (s)")
                        margin_r = gr.Number(value=0.12, label="Margin Right (s)")

                    with gr.Row():
                        threshold = gr.Number(value=-33, label="Audio Threshold (dB)")
                        stream = gr.Number(value=0, precision=0, label="Audio Stream")

                    preview_btn = gr.Button("🔍 预览切割效果 (极速)", variant="secondary")

                    preview_html = gr.HTML(
                        value=(
                            "<div style='color:#888; text-align:center; padding: 20px; "
                            "border: 1px dashed #ccc;'>点击上方按钮生成时间轴预览</div>"
                        )
                    )

                with gr.TabItem("🤖 AI Engine"):
                    vad_t = gr.Slider(0.1, 0.9, 0.36, label="AI 严格度 (推荐 0.36，越高越严格)")

                    ai_prev_btn = gr.Button("🔍 极速 AI 预览 (紫色)", variant="primary")

                    ai_prev_html = gr.HTML(
                        value=(
                            "<div style='color:#888; text-align:center; padding: 20px; "
                            "border: 1px dashed #ccc;'>等待 AI 预览</div>"
                        )
                    )

                    with gr.Accordion("⚙️ API 字幕配置中心 (全局应用)", open=True):
                        gr.Markdown("配置你的 API 信息，点击**保存**后，无论页面刷新还是断电重启都不会丢失。")

                        with gr.Row():
                            api_url = gr.Textbox(label="API URL", value=api_config["url"])
                            api_model = gr.Textbox(label="模型名称", value=api_config["model"])

                        api_key = gr.Textbox(
                            label="API Key",
                            type="password",
                            value=api_config["key"],
                            placeholder="填入 API Key"
                        )

                        save_api_btn = gr.Button("💾 永久保存 API 配置", size="sm")
                        api_save_status = gr.Markdown("")

                        gr.Markdown("字幕是否生成已移到下面的【📦 AI 导出内容】里勾选。")

                    with gr.Accordion("🧠 字幕语音识别引擎", open=True):
                        gr.Markdown(
                            f"原自动模式：抽取后的 FLAC 音频 ≤ {ASR_AUTO_API_MAX_FILE_MB:.0f}MB 且时长 ≤ {int(ASR_AUTO_API_MAX_DURATION_SEC // 60)} 分钟时优先走 API；"
                            "超过后自动切本地。新增 Modal 模式只在你主动选择时启用；"
                            f"Modal 会复用下面的 Whisper 模型/语言设置，默认 worker 为 {MODAL_ASR_APP_NAME}.{MODAL_ASR_FUNCTION_NAME}。"
                        )

                        asr_mode = gr.Radio(
                            choices=[
                                "自动：小视频 API / 大视频本地",
                                MODAL_ASR_MODE_AUTO,
                                "强制 API",
                                "强制本地",
                                MODAL_ASR_MODE_FORCE
                            ],
                            value="自动：小视频 API / 大视频本地",
                            label="字幕识别方式"
                        )

                        local_model_name = gr.Dropdown(
                            choices=["tiny", "base", "small", "medium"],
                            value=LOCAL_ASR_DEFAULT_MODEL,
                            label="本地 Whisper 模型"
                        )

                        local_language = gr.Dropdown(
                            choices=["auto", "zh", "en", "ja", "ko"],
                            value="auto",
                            label="本地识别语言"
                        )

                    with gr.Accordion("🧠 对话大模型智能剪辑 / 字幕润色", open=False):
                        gr.Markdown(
                            "这里接你的对话大模型 API。它不负责直接听音频，而是基于 ASR 文本判断哪些片段值得保留，"
                            "并可在最终 MP4 重新识别 SRT 后，只润色字幕文本、不改时间轴。"
                        )
                        with gr.Row():
                            llm_url = gr.Textbox(
                                label="对话大模型 API 地址 / 中转站地址",
                                value=api_config.get("llm_url", "https://api.openai.com"),
                                placeholder="例如 https://newapi.2004103.xyz / https://api.openai.com / https://generativelanguage.googleapis.com"
                            )
                            llm_provider = gr.Dropdown(
                                choices=LLM_PROVIDER_CHOICES,
                                value=api_config.get("llm_provider", "自动识别"),
                                label="接口协议 / 请求格式"
                            )
                            llm_model = gr.Textbox(
                                label="对话大模型名称",
                                value=api_config.get("llm_model", "gpt-5.5"),
                                placeholder="例如 gpt-5.5 / gemini-2.0-flash / claude-3-opus / abab6.5"
                            )
                        llm_key = gr.Textbox(
                            label="对话大模型 API Key",
                            type="password",
                            value=api_config.get("llm_key", ""),
                            placeholder="填入对话大模型 API Key"
                        )
                        llm_url_preview = gr.Markdown(llm_url_preview_text(api_config.get("llm_url", "https://api.openai.com"), api_config.get("llm_model", "gpt-5.5"), api_config.get("llm_provider", "自动识别")))
                        with gr.Row():
                            save_llm_btn = gr.Button("💾 永久保存对话大模型配置", size="sm")
                            test_llm_btn = gr.Button("🔌 测试对话大模型连通性", size="sm")
                        llm_save_status = gr.Markdown("")
                        llm_test_status = gr.Markdown("")

                        with gr.Row():
                            smart_clip = gr.Checkbox(
                                label="✅ 使用对话大模型智能过滤无效片段",
                                value=False
                            )
                            polish_srt = gr.Checkbox(
                                label="✅ 生成 SRT 后用对话大模型润色字幕文本",
                                value=False
                            )
                        srt_polish_level = gr.Dropdown(
                            choices=["轻度", "标准", "严格"],
                            value="轻度",
                            label="字幕优化程度",
                            info="只影响字幕文本润色，不改变时间轴。轻度最安全，标准会适度润色，严格可读性更强但更容易改动表达。"
                        )
                        smart_mode = gr.Dropdown(
                            choices=["宽松", "标准", "严格"],
                            value="标准",
                            label="智能剪辑严格度"
                        )
                        with gr.Row():
                            llm_clip_batch_size = gr.Number(
                                value=int(api_config.get("llm_clip_batch_size", 8)),
                                precision=0,
                                label="智能剪辑 LLM 每批片段数",
                                info="越小越稳定，建议 3-5；中转站 502/520/524 可调到 1-3。"
                            )
                            llm_srt_batch_size = gr.Number(
                                value=int(api_config.get("llm_srt_batch_size", 6)),
                                precision=0,
                                label="字幕纠错 LLM 每批字幕数",
                                info="越小越稳定，建议 5-8；字幕多或模型超时就调到 3-5。"
                            )
                        gr.Markdown(
                            "提示：智能剪辑会额外使用一次 ASR 识别原片候选片段，再把片段文字发给对话大模型判断 keep/drop。"
                            "如果没有配置字幕 ASR 或对话模型，系统会自动回退到原 VAD 剪辑。"
                        )

                    with gr.Accordion("📦 AI 导出内容", open=True):
                        gr.Markdown("按需勾选输出。XML / MP4 使用同一份 AI 剪辑片段；如果同时勾选 SRT + MP4，系统会先生成 MP4，再从最终 MP4 音频重新识别 SRT，优先保证字幕与成片声音同步。ZIP 只是把已勾选生成的文件打包。")
                        with gr.Row():
                            gen_xml = gr.Checkbox(label="生成 XML", value=True)
                            gen_srt = gr.Checkbox(label="生成 SRT 字幕", value=True)
                        with gr.Row():
                            gen_mp4 = gr.Checkbox(label="生成对应 MP4", value=True)
                            gen_zip = gr.Checkbox(label="打包 ZIP 下载", value=True)

                    ai_export_btn = gr.Button("🚀 按勾选项开始 AI 导出", variant="primary")

                    with gr.Accordion("♻️ 复用已导出文件：只重新生成字幕", open=False):
                        gr.Markdown(
                            "如果 `*_AI_EXPORT.mp4` 已经存在，可以只从这个 MP4 重新识别 SRT，"
                            "不会重新跑 VAD、智能剪辑或视频渲染。适合字幕润色失败、ASR 临时失败后补跑。"
                        )
                        polish_existing_srt_only = gr.Checkbox(
                            label="只润色已有 SRT，不重新识别音频",
                            value=False
                        )
                        regen_srt_btn = gr.Button("♻️ 只重新生成/润色 SRT（读取已导出 MP4）", variant="secondary")

                with gr.TabItem("📝 独立字幕生成"):
                    gr.Markdown(
                        "读取 `/mnt/nas_videos/input/srt` 目录下的视频或音频，只做字幕识别和字幕优化；"
                        "不调用 AI 剪辑、不生成 XML/MP4。这个模块有自己独立的 ASR 选择，"
                        "可以强制 API 或强制本地。为减少字幕时间轴漂移，独立字幕默认按 12 秒短块识别。"
                    )

                    with gr.Row():
                        srt_video = gr.Dropdown(
                            choices=get_srt_video_list(),
                            label="📂 选择 srt 目录内的文件",
                            value=get_srt_video_list()[0] if get_srt_video_list() else None
                        )

                        srt_refresh = gr.Button("🔄 刷新", size="sm")

                    with gr.Accordion("🎧 独立字幕识别引擎（只影响本模块）", open=True):
                        gr.Markdown(
                            "这里控制独立字幕生成使用 API、本地识别，或新增的 Modal GPU 识别。"
                            "如果你发现字幕内容和视频不对应，优先使用【强制 API】并确认模型是语音识别模型；"
                            "如果是长视频/批量 SRT，可以选择【强制 Modal GPU】。"
                        )
                        srt_asr_mode = gr.Radio(
                            choices=[
                                "自动：小视频 API / 大视频本地",
                                MODAL_ASR_MODE_AUTO,
                                "强制 API",
                                "强制本地",
                                MODAL_ASR_MODE_FORCE
                            ],
                            value="强制 API",
                            label="独立字幕识别方式"
                        )
                        with gr.Row():
                            srt_api_url = gr.Textbox(
                                label="字幕 ASR API URL",
                                value=api_config.get("url", "https://api.groq.com/openai/v1/audio/transcriptions"),
                                placeholder="例如 https://api.groq.com/openai/v1/audio/transcriptions"
                            )
                            srt_api_model = gr.Textbox(
                                label="字幕 ASR 模型",
                                value=api_config.get("model", "whisper-large-v3"),
                                placeholder="例如 whisper-large-v3，注意这里必须是语音识别模型，不是对话模型"
                            )
                        srt_api_key = gr.Textbox(
                            label="字幕 ASR API Key",
                            type="password",
                            value=api_config.get("key", ""),
                            placeholder="填入字幕识别 API Key"
                        )
                        with gr.Row():
                            srt_local_model_name = gr.Dropdown(
                                choices=["tiny", "base", "small", "medium"],
                                value=LOCAL_ASR_DEFAULT_MODEL,
                                label="本地 Whisper 模型"
                            )
                            srt_local_language = gr.Dropdown(
                                choices=["auto", "zh", "en", "ja", "ko"],
                                value="zh",
                                label="本地识别语言"
                            )
                        srt_save_asr_btn = gr.Button("💾 保存独立字幕 ASR 配置", size="sm")
                        srt_asr_save_status = gr.Markdown("")

                    with gr.Accordion("🧠 独立字幕优化（对话大模型，可选）", open=True):
                        gr.Markdown(
                            "这里是独立字幕模块自己的优化配置。它只润色字幕文本，不改变 SRT 时间轴。"
                        )
                        with gr.Row():
                            srt_polish_srt = gr.Checkbox(
                                label="✅ 生成后用对话大模型优化字幕文本",
                                value=False
                            )
                            srt_polish_existing_only = gr.Checkbox(
                                label="只优化已有同名 SRT，不重新识别音频",
                                value=False,
                                visible=False
                            )
                            srt_standalone_polish_level = gr.Dropdown(
                                choices=["轻度", "标准", "严格"],
                                value="轻度",
                                label="独立字幕优化程度",
                                info="只优化字幕文本，不改变时间轴。建议先用轻度，避免大模型改写过多导致观感像不同步。"
                            )
                            srt_llm_batch_size = gr.Number(
                                value=int(api_config.get("llm_srt_batch_size", 6)),
                                precision=0,
                                label="独立字幕 LLM 每批字幕数",
                                info="越小越稳定，建议 5-8；中转站报 520/524 就调到 3-5。"
                            )

                        with gr.Row():
                            srt_llm_url = gr.Textbox(
                                label="对话大模型 API 地址 / 中转站地址",
                                value=api_config.get("llm_url", "https://api.openai.com"),
                                placeholder="例如 https://newapi.2004103.xyz / https://api.openai.com / https://generativelanguage.googleapis.com"
                            )
                            srt_llm_provider = gr.Dropdown(
                                choices=LLM_PROVIDER_CHOICES,
                                value=api_config.get("llm_provider", "自动识别"),
                                label="接口协议 / 请求格式"
                            )
                            srt_llm_model = gr.Textbox(
                                label="对话大模型名称",
                                value=api_config.get("llm_model", "gpt-5.5"),
                                placeholder="例如 gpt-5.5 / gemini-2.0-flash / claude-3-opus / abab6.5"
                            )

                        srt_llm_key = gr.Textbox(
                            label="对话大模型 API Key",
                            type="password",
                            value=api_config.get("llm_key", ""),
                            placeholder="填入对话大模型 API Key"
                        )
                        srt_llm_url_preview = gr.Markdown(
                            llm_url_preview_text(
                                api_config.get("llm_url", "https://api.openai.com"),
                                api_config.get("llm_model", "gpt-5.5"),
                                api_config.get("llm_provider", "自动识别")
                            )
                        )
                        with gr.Row():
                            srt_save_llm_btn = gr.Button("💾 保存独立字幕优化模型配置", size="sm")
                            srt_test_llm_btn = gr.Button("🔌 测试独立字幕 LLM 连通性", size="sm")
                        srt_llm_save_status = gr.Markdown("")
                        srt_llm_test_status = gr.Markdown("")

                    srt_btn = gr.Button("🚀 生成/优化独立字幕 (.srt)", variant="primary", size="lg")
                    with gr.Row():
                        srt_batch_modal_overwrite = gr.Checkbox(
                            label="Modal 批量时覆盖已有同名 SRT",
                            value=False
                        )
                        srt_batch_modal_btn = gr.Button("☁️ Modal GPU 批量生成 srt 目录全部字幕", variant="secondary")
                    srt_status = gr.Textbox(label="生成日志", lines=10)
                    srt_file = gr.File(label="获取字幕文件")

                with gr.TabItem("🏷️ 视频标题生成"):
                    gr.Markdown(
                        "完全独立功能：你提供别人的标题、文章内容、GitHub 项目地址/README 或自己的想法，"
                        "AI 会以资深 YouTube 博主/标题策划身份，生成 10 个可挑选的视频标题。"
                    )
                    title_state = gr.State([])
                    title_reference_material = gr.Textbox(
                        label="素材 / 参考内容 / 别人的标题 / 文章 / GitHub 或网页 URL",
                        lines=12,
                        placeholder="可以粘贴：\n1. 别人的标题列表\n2. 文章内容\n3. GitHub 项目地址\n4. 你收集到的竞品标题\n5. 任何你想让 AI 参考的资料"
                    )
                    title_user_idea = gr.Textbox(
                        label="我的想法和侧重",
                        lines=5,
                        placeholder="例如：我想重点讲这个项目为什么适合普通人部署；或者我想做成避坑/教程/评测/观点类视频。"
                    )
                    with gr.Row():
                        title_channel_position = gr.Textbox(
                            label="频道定位",
                            value="中文科技频道 / AI工具 / 开源项目 / 效率工具",
                            placeholder="例如：科技频道、AI工具、开源项目、NAS、效率工具"
                        )
                        title_target_audience = gr.Textbox(
                            label="目标观众",
                            value="中文科技观众，包含普通用户和有一定动手能力的玩家",
                            placeholder="例如：小白用户、开发者、NAS玩家、AI工具用户"
                        )
                    with gr.Row():
                        title_audience_type = gr.Dropdown(
                            choices=TITLE_AUDIENCE_TYPE_CHOICES,
                            value="混合：普通用户 + 开发者",
                            label="观众类型",
                            info="影响标题是更人话还是更开发者向。"
                        )
                        title_technical_density = gr.Dropdown(
                            choices=TITLE_TECH_DENSITY_CHOICES,
                            value="低：尽量人话，不在标题放接口路径",
                            label="技术词密度",
                            info="低：少放 /v1/base_url 等术语；高：允许开发者标题。"
                        )
                    with gr.Row():
                        title_style = gr.Dropdown(
                            choices=["科技频道", "教程实操", "评测对比", "避坑警示", "观点分析", "项目推荐"],
                            value="科技频道",
                            label="标题方向"
                        )
                        title_strength = gr.Dropdown(
                            choices=TITLE_STRENGTH_CHOICES,
                            value="XHigh",
                            label="标题强度 / XHigh 选项",
                            info="XHigh 会更大胆、更强冲突和好奇心，但仍要求不虚假夸大。"
                        )
                        title_count = gr.Number(
                            value=10,
                            precision=0,
                            label="生成数量"
                        )
                    title_fetch_urls = gr.Checkbox(
                        value=True,
                        label="🔎 抓取我提供的 URL / GitHub README 内容作为参考"
                    )
                    with gr.Accordion("🌐 实时搜索 API（可选，用于参考 YouTube/全网类似主题）", open=True):
                        title_enable_realtime_search = gr.Checkbox(
                            value=api_config.get("title_search_provider", "关闭") != "关闭",
                            label="✅ 启用实时搜索参考标题"
                        )
                        title_search_query = gr.Textbox(
                            label="搜索关键词（可选；不填则先由 AI 总结成 3-5 个短搜索词）",
                            placeholder="可手动填多个关键词，用逗号/换行分隔；不填会让 AI 从素材和想法里提炼搜索词"
                        )
                        gr.Markdown("不填写时，系统会先调用标题生成 LLM，把长素材/想法总结成 3-5 个短搜索词，再分别搜索 YouTube/全网，避免把整段话直接丢给搜索 API。")
                        with gr.Row():
                            title_search_provider = gr.Dropdown(
                                choices=TITLE_SEARCH_PROVIDER_CHOICES,
                                value=api_config.get("title_search_provider", "关闭"),
                                label="搜索 API 类型"
                            )
                            title_search_scope = gr.Dropdown(
                                choices=TITLE_SEARCH_SCOPE_CHOICES,
                                value=api_config.get("title_search_scope", "YouTube + 全网"),
                                label="搜索范围"
                            )
                            title_search_max_results = gr.Number(
                                value=int(api_config.get("title_search_max_results", 6)),
                                precision=0,
                                label="搜索结果数"
                            )
                        with gr.Row():
                            title_search_url = gr.Textbox(
                                label="搜索 API 地址",
                                value=api_config.get("title_search_url", ""),
                                placeholder="可留空使用默认接口；SearxNG/自定义GET 必须填"
                            )
                            title_search_key = gr.Textbox(
                                label="搜索 API Key",
                                type="password",
                                value=api_config.get("title_search_key", ""),
                                placeholder="Brave/Serper/Tavily/SerpAPI/Bing 等填这里"
                            )
                        title_search_preview = gr.Markdown(
                            title_search_preview_text(
                                api_config.get("title_search_provider", "关闭"),
                                api_config.get("title_search_url", ""),
                                api_config.get("title_search_scope", "YouTube + 全网"),
                                api_config.get("title_search_max_results", 6)
                            )
                        )
                        with gr.Row():
                            title_save_search_btn = gr.Button("💾 保存搜索 API 配置", size="sm")
                            title_test_search_btn = gr.Button("🔎 测试搜索 API", size="sm")
                        title_search_status = gr.Markdown("")
                    with gr.Accordion("🧠 标题生成 LLM 配置（独立）", open=True):
                        with gr.Row():
                            title_llm_url = gr.Textbox(
                                label="标题生成 LLM API 地址 / 中转站地址",
                                value=api_config.get("title_llm_url") or api_config.get("cover_llm_url") or api_config.get("llm_url", "https://api.openai.com"),
                                placeholder="例如 https://newapi.2004103.xyz"
                            )
                            title_llm_provider = gr.Dropdown(
                                choices=LLM_PROVIDER_CHOICES,
                                value=api_config.get("title_llm_provider") or api_config.get("cover_llm_provider") or api_config.get("llm_provider", "自动识别"),
                                label="接口协议 / 请求格式"
                            )
                            title_llm_model = gr.Textbox(
                                label="标题生成 LLM 模型名称",
                                value=api_config.get("title_llm_model") or api_config.get("cover_llm_model") or api_config.get("llm_model", "gpt-5.5")
                            )
                        title_llm_key = gr.Textbox(
                            label="标题生成 LLM API Key",
                            type="password",
                            value=api_config.get("title_llm_key") or api_config.get("cover_llm_key") or api_config.get("llm_key", "")
                        )
                        title_llm_url_preview = gr.Markdown(
                            llm_url_preview_text(
                                api_config.get("title_llm_url") or api_config.get("cover_llm_url") or api_config.get("llm_url", "https://api.openai.com"),
                                api_config.get("title_llm_model") or api_config.get("cover_llm_model") or api_config.get("llm_model", "gpt-5.5"),
                                api_config.get("title_llm_provider") or api_config.get("cover_llm_provider") or api_config.get("llm_provider", "自动识别")
                            )
                        )
                        with gr.Row():
                            title_save_llm_btn = gr.Button("💾 保存标题生成 LLM 配置", size="sm")
                            title_test_llm_btn = gr.Button("🔌 测试标题生成 LLM", size="sm")
                        title_llm_save_status = gr.Markdown("")
                        title_llm_test_status = gr.Markdown("")
                    title_generate_btn = gr.Button("🚀 生成 10 个 YouTube 标题候选", variant="primary", size="lg")
                    title_status = gr.Textbox(label="生成日志", lines=8)
                    title_output = gr.Textbox(label="标题候选结果", lines=20)
                    with gr.Row():
                        title_choice = gr.Dropdown(choices=[], label="选择一个标题")
                        title_selected = gr.Textbox(label="已选择标题（可复制到封面/简介模块）")
                    title_file = gr.File(label="下载标题候选 Markdown")

                    with gr.Accordion("🧾 博客 / 文案生成（基于标题 + 实时搜索依据）", open=False):
                        gr.Markdown(
                            "这里会使用你生成后选择的标题，或者你手动填写的标题，先聚合实时搜索结果，"
                            "再让 AI 生成有依据的博客/文案大纲。搜索结果会作为事实依据，避免主观臆造。"
                        )
                        with gr.Row():
                            blog_title_source = gr.Dropdown(
                                choices=["使用已选择标题", "手动填写标题"],
                                value="使用已选择标题",
                                label="标题来源"
                            )
                            blog_manual_title = gr.Textbox(
                                label="手动标题 / 主题",
                                placeholder="如果不想用上面选中的标题，就在这里填写"
                            )
                        with gr.Row():
                            blog_mode = gr.Dropdown(
                                choices=["文案大纲", "博客大纲", "完整博客草稿", "视频口播稿大纲"],
                                value="文案大纲",
                                label="生成类型"
                            )
                            blog_style = gr.Dropdown(
                                choices=["客观科普", "科技教程", "观点分析", "爆款口播", "专业博客"],
                                value="客观科普",
                                label="写作风格"
                            )
                        blog_search_query = gr.Textbox(
                            label="博客/文案搜索关键词（可选）",
                            placeholder="不填则以标题为主自动提炼搜索词；建议填写更准确的检索词，比如：免费 AI API 额度 汇总"
                        )
                        blog_require_sources = gr.Checkbox(
                            value=True,
                            label="✅ 必须基于实时搜索来源生成；搜索不到有效依据就不生成"
                        )
                        blog_generate_btn = gr.Button("🧠 基于搜索依据生成博客 / 文案大纲", variant="secondary", size="lg")
                        blog_status = gr.Textbox(label="博客/文案生成日志", lines=8)
                        blog_output = gr.Textbox(label="博客/文案结果", lines=24)
                        blog_file = gr.File(label="下载博客/文案 Markdown")

                with gr.TabItem("📣 成品视频简介/章节"):
                    gr.Markdown(
                        "单独功能：选择你已经剪好并导出的成品 SRT，调用对话大模型分析视频主要内容，"
                        "生成 YouTube 标题建议、视频简介、章节索引和标签。不会自动触发，也不会重新剪辑/识别字幕。"
                    )
                    yt_finished_root = gr.Textbox(
                        label="📁 成品视频目录 / SRT 搜索目录",
                        value=FINISHED_VIDEO_ROOT,
                        placeholder="例如 /mnt/nas_videos/成品视频/第16期，也可以填 /mnt/nas_videos/成品视频"
                    )
                    gr.Markdown(
                        "默认会递归扫描这个目录下的 `.srt`，比如 `/mnt/nas_videos/成品视频/第16期/` 里的 mov/srt。"
                        "输出的 `_YouTube简介.md` 会保存到所选 SRT 的同一个目录。"
                    )
                    with gr.Row():
                        _yt_initial_files = list_youtube_srt_files(FINISHED_VIDEO_ROOT)
                        yt_srt_file = gr.Dropdown(
                            choices=_yt_initial_files,
                            value=_yt_initial_files[0] if _yt_initial_files else None,
                            label="📄 选择成品 SRT"
                        )
                        yt_srt_refresh = gr.Button("🔄 扫描/刷新 SRT 列表", size="sm")
                    yt_title_hint = gr.Textbox(
                        label="视频标题/补充说明（可选）",
                        placeholder="例如：NAS 自动剪辑工具演示 / 某个功能教程 / 今天这条视频主要讲什么"
                    )
                    with gr.Row():
                        yt_style = gr.Dropdown(
                            choices=["标准", "专业教程", "轻松口播", "营销转化", "简洁"],
                            value="标准",
                            label="简介风格"
                        )
                        yt_max_chapters = gr.Number(
                            value=12,
                            precision=0,
                            label="最多章节数"
                        )
                        yt_include_tags = gr.Checkbox(
                            value=True,
                            label="生成标签 / Hashtags"
                        )
                    with gr.Accordion("🧠 YouTube 文案分析 LLM 配置", open=False):
                        with gr.Row():
                            yt_llm_url = gr.Textbox(
                                label="对话大模型 API 地址 / 中转站地址",
                                value=api_config.get("llm_url", "https://api.openai.com"),
                                placeholder="例如 https://newapi.2004103.xyz"
                            )
                            yt_llm_provider = gr.Dropdown(
                                choices=LLM_PROVIDER_CHOICES,
                                value=api_config.get("llm_provider", "自动识别"),
                                label="接口协议 / 请求格式"
                            )
                            yt_llm_model = gr.Textbox(
                                label="对话大模型名称",
                                value=api_config.get("llm_model", "gpt-5.5")
                            )
                        yt_llm_key = gr.Textbox(
                            label="对话大模型 API Key",
                            type="password",
                            value=api_config.get("llm_key", "")
                        )
                        yt_llm_url_preview = gr.Markdown(
                            llm_url_preview_text(
                                api_config.get("llm_url", "https://api.openai.com"),
                                api_config.get("llm_model", "gpt-5.5"),
                                api_config.get("llm_provider", "自动识别")
                            )
                        )
                        with gr.Row():
                            yt_save_llm_btn = gr.Button("💾 保存 LLM 配置", size="sm")
                            yt_test_llm_btn = gr.Button("🔌 测试 LLM 连通性", size="sm")
                        yt_llm_save_status = gr.Markdown("")
                        yt_llm_test_status = gr.Markdown("")
                    yt_generate_btn = gr.Button("🚀 根据 SRT 生成 YouTube 简介 / 章节", variant="primary", size="lg")
                    yt_status = gr.Textbox(label="生成日志", lines=8)
                    yt_file = gr.File(label="下载 YouTube 简介文件")
                    yt_output = gr.Textbox(label="YouTube 简介预览", lines=18)


                with gr.TabItem("🖼️ 成品视频封面生成"):
                    gr.Markdown(
                        "工作流：先填写视频标题，由对话大模型生成可审核的封面提示词候选；"
                        "你确认或改进提示词后，再手动点击生图。全文 SRT 只作为参考，封面主题以视频标题为主。"
                    )
                    cover_finished_root = gr.Textbox(
                        label="📁 成品视频目录 / SRT 搜索目录",
                        value=FINISHED_VIDEO_ROOT,
                        placeholder="例如 /mnt/nas_videos/成品视频/第16期"
                    )
                    with gr.Row():
                        _cover_initial_files = list_youtube_srt_files(FINISHED_VIDEO_ROOT)
                        cover_srt_file = gr.Dropdown(
                            choices=_cover_initial_files,
                            value=_cover_initial_files[0] if _cover_initial_files else None,
                            label="📄 选择成品 SRT"
                        )
                        cover_srt_refresh = gr.Button("🔄 扫描/刷新 SRT 列表", size="sm")
                    cover_prompt_state = gr.State([])
                    cover_video_title = gr.Textbox(
                        label="视频标题（主要依据）",
                        lines=2,
                        placeholder="例如：我给你提供视频标题，你根据标题生成 YouTube 科技频道封面。我的标题是：..."
                    )
                    with gr.Row():
                        cover_style = gr.Dropdown(
                            choices=["YouTube 爆款", "专业教程", "科技评测", "口播分享", "极简高级"],
                            value="YouTube 爆款",
                            label="封面风格"
                        )
                        cover_ratio = gr.Dropdown(
                            choices=["16:9", "1:1", "9:16"],
                            value="16:9",
                            label="画面比例"
                        )
                    cover_use_llm = gr.Checkbox(
                        value=True,
                        label="🧠 用对话大模型根据标题生成 / 改进提示词"
                    )
                    with gr.Accordion("🧠 封面提示词 LLM 配置（独立）", open=True):
                        with gr.Row():
                            cover_llm_url = gr.Textbox(
                                label="提示词 LLM API 地址 / 中转站地址",
                                value=api_config.get("cover_llm_url") or api_config.get("llm_url", "https://api.openai.com"),
                                placeholder="例如 https://newapi.2004103.xyz"
                            )
                            cover_llm_provider = gr.Dropdown(
                                choices=LLM_PROVIDER_CHOICES,
                                value=api_config.get("cover_llm_provider") or api_config.get("llm_provider", "自动识别"),
                                label="接口协议 / 请求格式"
                            )
                            cover_llm_model = gr.Textbox(
                                label="提示词 LLM 模型名称",
                                value=api_config.get("cover_llm_model") or api_config.get("llm_model", "gpt-5.5")
                            )
                        cover_llm_key = gr.Textbox(
                            label="提示词 LLM API Key",
                            type="password",
                            value=api_config.get("cover_llm_key") or api_config.get("llm_key", "")
                        )
                        cover_llm_url_preview = gr.Markdown(
                            llm_url_preview_text(
                                api_config.get("cover_llm_url") or api_config.get("llm_url", "https://api.openai.com"),
                                api_config.get("cover_llm_model") or api_config.get("llm_model", "gpt-5.5"),
                                api_config.get("cover_llm_provider") or api_config.get("llm_provider", "自动识别")
                            )
                        )
                        with gr.Row():
                            cover_save_llm_btn = gr.Button("💾 保存提示词 LLM 配置", size="sm")
                            cover_test_llm_btn = gr.Button("🔌 测试提示词 LLM", size="sm")
                        cover_llm_save_status = gr.Markdown("")
                        cover_llm_test_status = gr.Markdown("")
                    with gr.Row():
                        cover_headline = gr.Textbox(
                            label="封面大字（可手动改）",
                            placeholder="例如：3分钟搞懂 NAS 自动剪辑"
                        )
                        cover_subtitle = gr.Textbox(
                            label="封面副标题（可选）",
                            placeholder="例如：效率直接翻倍"
                        )
                    cover_notes = gr.Textbox(
                        label="补充说明 / 画面要求（可选）",
                        placeholder="例如：要有人物口播感、科技感、蓝黑色调、不要太花"
                    )
                    cover_prompt_choice = gr.Dropdown(
                        choices=[],
                        label="提示词候选方案（先选一个，再审核/编辑）",
                        interactive=True
                    )
                    cover_prompt = gr.Textbox(
                        label="最终图片提示词（可编辑，确认后再生图）",
                        lines=10,
                        placeholder="这里会自动生成给 gpt-image-2 的提示词；你也可以手动改。"
                    )
                    gr.Markdown(
                        "提示词生成 / 改进使用上面的**封面提示词 LLM 配置**；真正出图时走下面单独配置的图片模型接口。"
                    )
                    cover_refine_notes = gr.Textbox(
                        label="改进意见（只改提示词，不直接生图）",
                        lines=4,
                        placeholder="例如：更简约一点，标题字更大，画面加入 NAS/芯片/服务器机房，不要人物，不要太赛博。"
                    )
                    with gr.Row():
                        cover_draft_btn = gr.Button("🧠 根据标题生成提示词候选", variant="secondary")
                        cover_refine_btn = gr.Button("🔁 根据改进意见重写提示词", variant="secondary")

                    with gr.Accordion("🖼️ 图片模型配置（独立）", open=True):
                        cover_img_api_mode = gr.Dropdown(
                            choices=IMAGE_API_MODE_CHOICES,
                            value=api_config.get("image_api_mode", "Responses image tool"),
                            label="图片接口模式"
                        )
                        cover_img_response_model = gr.Textbox(
                            label="Responses 主模型（仅 Responses image tool 模式）",
                            value=api_config.get("image_response_model", "gpt-5.5"),
                            placeholder="例如 gpt-5.5 / gpt-5 / 你的中转站支持的可调用工具主模型"
                        )
                        with gr.Row():
                            cover_img_url = gr.Textbox(
                                label="图片模型 API 地址 / 中转站地址",
                                value=api_config.get("image_url", api_config.get("llm_url", "https://api.openai.com")),
                                placeholder="例如 https://newapi.2004103.xyz 或 https://api.openai.com"
                            )
                            cover_img_model = gr.Textbox(
                                label="图片模型名称 / 别名",
                                value=api_config.get("image_model", "gpt-image-2"),
                                placeholder="Images generations 模式使用；Responses 模式可填中转站图片别名作记录"
                            )
                        cover_img_key = gr.Textbox(
                            label="图片模型 API Key",
                            type="password",
                            value=api_config.get("image_key", api_config.get("llm_key", "")),
                            placeholder="填入图片模型 API Key"
                        )
                        cover_img_url_preview = gr.Markdown(
                            image_url_preview_text(
                                api_config.get("image_api_mode", "Responses image tool"),
                                api_config.get("image_url", api_config.get("llm_url", "https://api.openai.com")),
                                api_config.get("image_response_model", "gpt-5.5"),
                                api_config.get("image_model", "gpt-image-2")
                            )
                        )
                        with gr.Row():
                            cover_save_img_btn = gr.Button("💾 保存图片模型配置", size="sm")
                            cover_test_img_btn = gr.Button("🔌 测试图片接口", size="sm")
                        cover_img_save_status = gr.Markdown("")
                        cover_img_test_status = gr.Markdown("")

                    cover_image_count = gr.Slider(
                        minimum=1,
                        maximum=4,
                        value=1,
                        step=1,
                        label="一次生成张数"
                    )
                    cover_generate_btn = gr.Button("🎨 确认提示词并生成封面", variant="primary", size="lg")
                    cover_status = gr.Textbox(label="生成日志", lines=10)
                    cover_gallery = gr.Gallery(label="封面候选图")
                    cover_image = gr.Image(label="封面预览", type="filepath")
                    cover_file = gr.File(label="下载首张封面文件")

                with gr.TabItem("Timeline"):
                    auto_resolution = gr.Checkbox(
                        value=True,
                        label="✅ 自动识别原视频分辨率导出"
                    )

                    gr.Markdown(
                        "开启后：原片是多少分辨率，就导出多少分辨率。"
                        "关闭后：使用下面的 Width / Height 自定义分辨率。"
                    )

                    with gr.Row():
                        width = gr.Number(value=1920, precision=0, label="自定义 Width")
                        height = gr.Number(value=1080, precision=0, label="自定义 Height")

                    bg_color = gr.ColorPicker(value="#000000", label="Background")

                with gr.TabItem("Export"):
                    gr.Markdown(
                        "需要系统直接导出视频时，选择 **Media File**。现在 Media File 会先用 auto-editor 分析剪辑点，再用 FFmpeg 渲染 MP4，所以可以使用 FFmpeg 支持的 h264_vaapi 硬件编码；如果 VAAPI 失败会自动回退 libx264。"
                    )

                    export_as = gr.Dropdown(
                        choices=[
                            "Media File",
                            "Premiere Pro (.xml)",
                            "DaVinci Resolve (.fcpxml)",
                            "Final Cut Pro (.fcpxml)"
                        ],
                        value="Media File",
                        label="Export as"
                    )

                    video_codec_choices = get_available_video_codecs()
                    v_codec = gr.Dropdown(
                        choices=video_codec_choices,
                        value=get_default_video_codec(),
                        label="Video Encoder (仅 Media File)"
                    )

                    a_codec = gr.Dropdown(
                        choices=["aac"],
                        value="aac",
                        label="Audio Encoder (仅 Media File)"
                    )

                    export_btn = gr.Button("🚀 2. 执行自动导出", variant="primary", size="lg")

    # 原版事件绑定
    refresh_btn.click(
        fn=lambda: gr.update(
            choices=get_video_list(),
            value=get_video_list()[0] if get_video_list() else None
        ),
        outputs=[video_dropdown]
    )

    preview_btn.click(
        fn=generate_preview,
        inputs=[video_dropdown, margin_l, margin_r, threshold, stream],
        outputs=[preview_html]
    )

    export_btn.click(
        fn=run_auto_editor,
        inputs=[
            video_dropdown,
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
            a_codec
        ],
        outputs=[file_output, status_text, export_progress_html]
    )

    # 保存配置事件绑定
    save_api_btn.click(
        fn=save_config,
        inputs=[api_url, api_model, api_key],
        outputs=[api_save_status]
    )

    for _llm_component in [llm_url, llm_model, llm_provider]:
        _llm_component.change(
            fn=llm_url_preview_text,
            inputs=[llm_url, llm_model, llm_provider],
            outputs=[llm_url_preview],
            queue=False
        )

    save_llm_btn.click(
        fn=save_llm_config,
        inputs=[llm_url, llm_provider, llm_model, llm_key, llm_clip_batch_size, llm_srt_batch_size],
        outputs=[llm_save_status],
        queue=False
    )

    test_llm_btn.click(
        fn=test_llm_connectivity,
        inputs=[llm_url, llm_provider, llm_model, llm_key],
        outputs=[llm_test_status],
        queue=False
    )

    for _srt_llm_component in [srt_llm_url, srt_llm_model, srt_llm_provider]:
        _srt_llm_component.change(
            fn=llm_url_preview_text,
            inputs=[srt_llm_url, srt_llm_model, srt_llm_provider],
            outputs=[srt_llm_url_preview],
            queue=False
        )

    srt_save_llm_btn.click(
        fn=save_llm_config,
        inputs=[srt_llm_url, srt_llm_provider, srt_llm_model, srt_llm_key, llm_clip_batch_size, srt_llm_batch_size],
        outputs=[srt_llm_save_status],
        queue=False
    )

    srt_test_llm_btn.click(
        fn=test_llm_connectivity,
        inputs=[srt_llm_url, srt_llm_provider, srt_llm_model, srt_llm_key],
        outputs=[srt_llm_test_status],
        queue=False
    )

    srt_save_asr_btn.click(
        fn=save_config,
        inputs=[srt_api_url, srt_api_model, srt_api_key],
        outputs=[srt_asr_save_status],
        queue=False
    )

    # 独立 AI 剪辑事件绑定
    ai_prev_btn.click(
        fn=lambda v, ml, mr, vt, w, h, ar, gs, au, ak, am:
            run_ai_analysis(v, ml, mr, vt, False, w, h, ar, gs, au, ak, am)[0],
        inputs=[
            video_dropdown,
            margin_l,
            margin_r,
            vad_t,
            width,
            height,
            auto_resolution,
            gen_srt,
            api_url,
            api_key,
            api_model
        ],
        outputs=[ai_prev_html]
    )

    ai_export_btn.click(
        fn=start_ai_export_background,
        inputs=[
            video_dropdown,
            margin_l,
            margin_r,
            vad_t,
            width,
            height,
            auto_resolution,
            gen_xml,
            gen_srt,
            gen_mp4,
            gen_zip,
            api_url,
            api_key,
            api_model,
            asr_mode,
            local_model_name,
            local_language,
            bg_color,
            v_codec,
            a_codec,
            smart_clip,
            smart_mode,
            polish_srt,
            llm_url,
            llm_key,
            llm_model,
            llm_provider,
            srt_polish_level,
            llm_clip_batch_size,
            llm_srt_batch_size
        ],
        outputs=[status_text, file_output, export_progress_html],
        queue=False
    )

    regen_srt_btn.click(
        fn=start_regenerate_srt_background,
        inputs=[
            video_dropdown,
            api_url,
            api_key,
            api_model,
            asr_mode,
            local_model_name,
            local_language,
            polish_srt,
            llm_url,
            llm_key,
            llm_model,
            llm_provider,
            polish_existing_srt_only,
            srt_polish_level,
            llm_srt_batch_size
        ],
        outputs=[status_text, file_output, export_progress_html],
        queue=False
    )

    refresh_job_btn.click(
        fn=refresh_background_job_status,
        outputs=[status_text, file_output, export_progress_html],
        queue=False
    )

    # 5 秒自动轮询：只刷新状态文字和进度条，不把 MP4/ZIP 塞进下载组件。
    # 下载文件仍然通过“刷新/恢复后台任务进度”手动获取，避免前端反复处理大文件。
    progress_timer.tick(
        fn=refresh_background_job_status_light,
        outputs=[status_text, file_output, export_progress_html],
        queue=False
    )

    # 独立 SRT 面板事件绑定
    srt_refresh.click(
        fn=lambda: gr.update(
            choices=get_srt_video_list(),
            value=get_srt_video_list()[0] if get_srt_video_list() else None
        ),
        outputs=[srt_video]
    )

    srt_btn.click(
        fn=generate_standalone_srt,
        inputs=[
            srt_video,
            srt_api_url,
            srt_api_key,
            srt_api_model,
            srt_asr_mode,
            srt_local_model_name,
            srt_local_language,
            srt_polish_srt,
            srt_llm_url,
            srt_llm_key,
            srt_llm_model,
            srt_llm_provider,
            srt_standalone_polish_level,
            srt_llm_batch_size
        ],
        outputs=[srt_status, srt_file]
    )


    srt_batch_modal_btn.click(
        fn=generate_standalone_srt_batch_modal,
        inputs=[
            srt_api_url,
            srt_api_key,
            srt_api_model,
            srt_local_model_name,
            srt_local_language,
            srt_batch_modal_overwrite,
            srt_polish_srt,
            srt_llm_url,
            srt_llm_key,
            srt_llm_model,
            srt_llm_provider,
            srt_standalone_polish_level,
            srt_llm_batch_size
        ],
        outputs=[srt_status, srt_file]
    )


    # 独立 YouTube 标题生成事件绑定
    for _title_search_component in [title_search_provider, title_search_url, title_search_scope, title_search_max_results]:
        _title_search_component.change(
            fn=title_search_preview_text,
            inputs=[title_search_provider, title_search_url, title_search_scope, title_search_max_results],
            outputs=[title_search_preview],
            queue=False
        )

    title_save_search_btn.click(
        fn=save_title_search_config,
        inputs=[title_search_provider, title_search_url, title_search_key, title_search_scope, title_search_max_results],
        outputs=[title_search_status],
        queue=False
    )

    title_test_search_btn.click(
        fn=test_title_search_api,
        inputs=[title_search_provider, title_search_url, title_search_key, title_search_scope, title_search_max_results, title_search_query],
        outputs=[title_search_status],
        queue=False
    )

    for _title_llm_component in [title_llm_url, title_llm_model, title_llm_provider]:
        _title_llm_component.change(
            fn=llm_url_preview_text,
            inputs=[title_llm_url, title_llm_model, title_llm_provider],
            outputs=[title_llm_url_preview],
            queue=False
        )

    title_save_llm_btn.click(
        fn=save_title_llm_config,
        inputs=[title_llm_url, title_llm_provider, title_llm_model, title_llm_key],
        outputs=[title_llm_save_status],
        queue=False
    )

    title_test_llm_btn.click(
        fn=test_llm_connectivity,
        inputs=[title_llm_url, title_llm_provider, title_llm_model, title_llm_key],
        outputs=[title_llm_test_status],
        queue=False
    )

    title_generate_btn.click(
        fn=generate_youtube_title_candidates,
        inputs=[
            title_reference_material,
            title_user_idea,
            title_channel_position,
            title_target_audience,
            title_audience_type,
            title_technical_density,
            title_style,
            title_strength,
            title_count,
            title_fetch_urls,
            title_enable_realtime_search,
            title_search_query,
            title_search_provider,
            title_search_url,
            title_search_key,
            title_search_scope,
            title_search_max_results,
            title_llm_url,
            title_llm_key,
            title_llm_model,
            title_llm_provider,
        ],
        outputs=[title_status, title_output, title_file, title_choice, title_state, title_selected],
        queue=False
    )

    title_choice.change(
        fn=select_youtube_title_candidate,
        inputs=[title_choice, title_state],
        outputs=[title_selected],
        queue=False
    )

    blog_generate_btn.click(
        fn=generate_blog_copy_from_title,
        inputs=[
            blog_title_source,
            title_selected,
            blog_manual_title,
            title_reference_material,
            title_user_idea,
            title_channel_position,
            title_target_audience,
            blog_mode,
            blog_style,
            blog_search_query,
            blog_require_sources,
            title_fetch_urls,
            title_enable_realtime_search,
            title_search_provider,
            title_search_url,
            title_search_key,
            title_search_scope,
            title_search_max_results,
            title_llm_url,
            title_llm_key,
            title_llm_model,
            title_llm_provider,
        ],
        outputs=[blog_status, blog_output, blog_file],
        queue=False
    )

    # 成品视频封面生成事件绑定
    cover_srt_refresh.click(
        fn=lambda root_dir: gr.update(
            choices=list_youtube_srt_files(root_dir),
            value=list_youtube_srt_files(root_dir)[0] if list_youtube_srt_files(root_dir) else None
        ),
        inputs=[cover_finished_root],
        outputs=[cover_srt_file],
        queue=False
    )

    cover_finished_root.change(
        fn=lambda root_dir: gr.update(
            choices=list_youtube_srt_files(root_dir),
            value=list_youtube_srt_files(root_dir)[0] if list_youtube_srt_files(root_dir) else None
        ),
        inputs=[cover_finished_root],
        outputs=[cover_srt_file],
        queue=False
    )

    for _cover_llm_component in [cover_llm_url, cover_llm_model, cover_llm_provider]:
        _cover_llm_component.change(
            fn=llm_url_preview_text,
            inputs=[cover_llm_url, cover_llm_model, cover_llm_provider],
            outputs=[cover_llm_url_preview],
            queue=False
        )

    cover_save_llm_btn.click(
        fn=save_cover_llm_config,
        inputs=[cover_llm_url, cover_llm_provider, cover_llm_model, cover_llm_key],
        outputs=[cover_llm_save_status],
        queue=False
    )

    cover_test_llm_btn.click(
        fn=test_llm_connectivity,
        inputs=[cover_llm_url, cover_llm_provider, cover_llm_model, cover_llm_key],
        outputs=[cover_llm_test_status],
        queue=False
    )

    for _cover_img_component in [cover_img_api_mode, cover_img_url, cover_img_response_model, cover_img_model]:
        _cover_img_component.change(
            fn=image_url_preview_text,
            inputs=[cover_img_api_mode, cover_img_url, cover_img_response_model, cover_img_model],
            outputs=[cover_img_url_preview],
            queue=False
        )

    cover_save_img_btn.click(
        fn=save_image_config,
        inputs=[cover_img_api_mode, cover_img_url, cover_img_response_model, cover_img_model, cover_img_key],
        outputs=[cover_img_save_status],
        queue=False
    )

    cover_test_img_btn.click(
        fn=test_image_connectivity,
        inputs=[cover_img_api_mode, cover_img_url, cover_img_response_model, cover_img_model, cover_img_key],
        outputs=[cover_img_test_status],
        queue=False
    )

    cover_prompt_choice.change(
        fn=select_cover_prompt_candidate,
        inputs=[cover_prompt_choice, cover_prompt_state],
        outputs=[cover_headline, cover_subtitle, cover_prompt],
        queue=False
    )

    cover_draft_btn.click(
        fn=draft_cover_plan_from_srt,
        inputs=[
            cover_srt_file,
            cover_video_title,
            cover_headline,
            cover_subtitle,
            cover_style,
            cover_notes,
            cover_ratio,
            cover_use_llm,
            cover_llm_url,
            cover_llm_key,
            cover_llm_model,
            cover_llm_provider,
        ],
        outputs=[cover_status, cover_prompt_choice, cover_prompt_state, cover_headline, cover_subtitle, cover_prompt],
        queue=False
    )

    cover_refine_btn.click(
        fn=refine_cover_prompt_with_llm,
        inputs=[
            cover_srt_file,
            cover_video_title,
            cover_headline,
            cover_subtitle,
            cover_prompt,
            cover_style,
            cover_notes,
            cover_refine_notes,
            cover_ratio,
            cover_use_llm,
            cover_llm_url,
            cover_llm_key,
            cover_llm_model,
            cover_llm_provider,
        ],
        outputs=[cover_status, cover_prompt_choice, cover_prompt_state, cover_headline, cover_subtitle, cover_prompt],
        queue=False
    )

    cover_generate_btn.click(
        fn=generate_thumbnail_image,
        inputs=[
            cover_srt_file,
            cover_video_title,
            cover_headline,
            cover_subtitle,
            cover_prompt,
            cover_style,
            cover_notes,
            cover_ratio,
            cover_image_count,
            cover_img_api_mode,
            cover_img_url,
            cover_img_response_model,
            cover_img_model,
            cover_img_key,
        ],
        outputs=[cover_status, cover_gallery, cover_image, cover_file, cover_prompt],
        queue=False
    )

    # YouTube 简介 / 章节生成事件绑定
    yt_srt_refresh.click(
        fn=lambda root_dir: gr.update(
            choices=list_youtube_srt_files(root_dir),
            value=list_youtube_srt_files(root_dir)[0] if list_youtube_srt_files(root_dir) else None
        ),
        inputs=[yt_finished_root],
        outputs=[yt_srt_file],
        queue=False
    )

    yt_finished_root.change(
        fn=lambda root_dir: gr.update(
            choices=list_youtube_srt_files(root_dir),
            value=list_youtube_srt_files(root_dir)[0] if list_youtube_srt_files(root_dir) else None
        ),
        inputs=[yt_finished_root],
        outputs=[yt_srt_file],
        queue=False
    )

    for _yt_llm_component in [yt_llm_url, yt_llm_model, yt_llm_provider]:
        _yt_llm_component.change(
            fn=llm_url_preview_text,
            inputs=[yt_llm_url, yt_llm_model, yt_llm_provider],
            outputs=[yt_llm_url_preview],
            queue=False
        )

    yt_save_llm_btn.click(
        fn=save_llm_config,
        inputs=[yt_llm_url, yt_llm_provider, yt_llm_model, yt_llm_key, llm_clip_batch_size, llm_srt_batch_size],
        outputs=[yt_llm_save_status],
        queue=False
    )

    yt_test_llm_btn.click(
        fn=test_llm_connectivity,
        inputs=[yt_llm_url, yt_llm_provider, yt_llm_model, yt_llm_key],
        outputs=[yt_llm_test_status],
        queue=False
    )

    yt_generate_btn.click(
        fn=generate_youtube_metadata_from_srt,
        inputs=[
            yt_srt_file,
            yt_title_hint,
            yt_style,
            yt_max_chapters,
            yt_include_tags,
            yt_llm_url,
            yt_llm_key,
            yt_llm_model,
            yt_llm_provider
        ],
        outputs=[yt_status, yt_file, yt_output]
    )

    demo.load(
        fn=refresh_ui_config_fields,
        inputs=None,
        outputs=[component for component, _ in _ui_config_refresh_pairs()],
        queue=False,
    )



# ================= VAD 对齐字幕识别覆盖版 =================
# 说明：之前的固定 12s/25s 分块 ASR 在长视频上可能出现时间轴逐渐漂移。
# 这里覆盖 transcribe_final_mp4_for_srt：先用 Silero VAD 找真实说话段，再对每个说话段/小组做 ASR。
# SRT 时间直接绑定到 VAD 说话段，避免“刚开始对应、后面越来越偏”。
OLD_CHUNK_TRANSCRIBE_FOR_SRT = transcribe_final_mp4_for_srt


def _merge_and_split_vad_segments(vad_seconds, media_duration, merge_gap=0.75, max_chunk_sec=12.0, pad_left=0.28, pad_right=0.38):
    """把 VAD 原始说话段合并成适合 ASR 的小段，同时限制单段最大时长。"""
    raw = []
    for s, e in vad_seconds:
        s = max(0.0, float(s) - pad_left)
        e = min(float(media_duration), float(e) + pad_right)
        if e > s + 0.12:
            raw.append([s, e])
    raw.sort(key=lambda x: x[0])

    merged = []
    for s, e in raw:
        if not merged or s - merged[-1][1] > merge_gap:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)

    out = []
    for s, e in merged:
        dur = e - s
        if dur <= max_chunk_sec:
            out.append([s, e])
            continue
        cursor = s
        # 对超长连续讲话做固定小块切分，避免 ASR 一次返回超长文本后再按字符硬拆导致错位。
        while cursor < e - 0.05:
            end = min(e, cursor + max_chunk_sec)
            out.append([cursor, end])
            cursor = end
    return out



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


def _add_gap_recovery_windows(vad_windows, audio_data, sr, media_duration, max_gap_chunk=10.0):
    """
    VAD 对齐能解决漂移，但太严格会漏字幕。
    这里对 VAD 窗口之间的空档做轻量补洞：如果空档里不是纯静音，就加入 ASR 窗口。
    这样可以覆盖轻声、句尾、模型漏判的人声，同时仍避免整段长音频一次性 ASR 漂移。
    """
    if not vad_windows:
        return [[0.0, min(media_duration, max_gap_chunk)]] if media_duration > 0 else []

    windows = sorted([[max(0.0, float(s)), min(media_duration, float(e))] for s, e in vad_windows if e > s], key=lambda x: x[0])
    noise_floor = _estimate_noise_floor(audio_data, sr)
    recovered = []

    # 头部、中间、尾部都检查，避免开头第一句话/结尾轻声被 VAD 漏掉。
    boundaries = []
    prev_end = 0.0
    for s, e in windows:
        if s - prev_end >= 1.0:
            boundaries.append([prev_end, s])
        prev_end = max(prev_end, e)
    if media_duration - prev_end >= 1.0:
        boundaries.append([prev_end, media_duration])

    for gs, ge in boundaries:
        # 两侧留一点安全边界，避免和已有 VAD 窗口重叠太多。
        gs = max(0.0, gs)
        ge = min(media_duration, ge)
        if ge <= gs + 0.35:
            continue
        cursor = gs
        while cursor < ge - 0.25:
            end = min(ge, cursor + max_gap_chunk)
            si = max(0, int(cursor * sr))
            ei = min(len(audio_data), int(end * sr))
            chunk = audio_data[si:ei]
            # 均值和峰值同时看；轻声可能均值不高，但局部峰值会高于噪声底。
            mean_db = _audio_db(chunk)
            peak_db = -120.0
            try:
                if len(chunk):
                    peak = float(np.max(np.abs(chunk)))
                    peak_db = 20.0 * np.log10(peak + 1e-12)
            except Exception:
                pass
            # 标准相对宽松：宁可让 ASR 多看一点，也不要漏话。纯静音通常会被挡掉。
            if mean_db >= noise_floor + 2.5 or peak_db >= noise_floor + 10.0:
                recovered.append([cursor, end])
            cursor = end

    if recovered:
        windows.extend(recovered)
        windows.sort(key=lambda x: x[0])
        # 重新合并重叠/贴近窗口。
        merged = []
        for s, e in windows:
            if not merged or s - merged[-1][1] > 0.15:
                merged.append([s, e])
            else:
                merged[-1][1] = max(merged[-1][1], e)
        windows = merged
    return windows

def transcribe_final_mp4_for_srt(input_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language, chunk_sec=25.0):
    """
    VAD 对齐版 SRT 识别：
    - 先把当前媒体完整抽成 16k 单声道音频；
    - 用 Silero VAD 找真正说话的时间段；
    - 逐个说话段写成短 FLAC 给 ASR；
    - ASR 结果的时间轴以 VAD 段为锚点回填。

    这样比固定 12s/25s 分块更稳，尤其是录屏/VFR/长视频，能避免字幕越往后越漂。
    """
    tmp_full_audio = os.path.join(LOCAL_TMP_DIR, f"asr_vad_full_{os.getpid()}_{int(time.time()*1000)}.flac")
    tmp_chunks = []
    try:
        ok, msg = extract_audio_for_asr(input_path, tmp_full_audio)
        if not ok:
            # 如果完整抽音频失败，回退旧版固定分块。
            segs, fallback, old_log = OLD_CHUNK_TRANSCRIBE_FOR_SRT(
                input_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language, chunk_sec=chunk_sec
            )
            return segs, fallback, msg + "\n\n⚠️ 已回退旧版固定分块识别。\n" + old_log

        audio_data, sr = sf.read(tmp_full_audio)
        if len(getattr(audio_data, "shape", [])) > 1:
            audio_data = np.mean(audio_data, axis=1)
        audio_data = audio_data.astype(np.float32)
        media_duration = len(audio_data) / float(sr or 16000)
        if media_duration <= 0:
            return [], "", "⚠️ 抽取音频为空，无法生成 SRT。"

        logs = [
            "🎯 字幕来源: 当前媒体音频 VAD 对齐识别",
            f"⏱️ 音频时长: {media_duration:.1f}s",
            "🧭 时间轴策略: VAD 锚定 + 间隙补洞 ASR，优先保证字幕覆盖率与时间同步"
        ]

        if not AI_READY:
            segs, fallback, old_log = OLD_CHUNK_TRANSCRIBE_FOR_SRT(
                input_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language, chunk_sec=chunk_sec
            )
            return segs, fallback, "\n".join(logs + ["⚠️ Silero VAD 未加载，已回退旧版固定分块识别。", old_log])

        try:
            wav = torch.from_numpy(audio_data).float().unsqueeze(0)
            speech_ts = get_speech_timestamps(
                wav,
                vad_model,
                sampling_rate=int(sr),
                threshold=0.25,
                min_speech_duration_ms=90,
                min_silence_duration_ms=420,
                speech_pad_ms=0
            )
        except Exception as e:
            segs, fallback, old_log = OLD_CHUNK_TRANSCRIBE_FOR_SRT(
                input_path, api_url, api_key, api_model, asr_mode, local_model_name, local_language, chunk_sec=chunk_sec
            )
            return segs, fallback, "\n".join(logs + [f"⚠️ VAD 分析失败，已回退旧版固定分块识别: {e}", old_log])

        vad_seconds = [(x["start"] / float(sr), x["end"] / float(sr)) for x in speech_ts]
        asr_windows = _merge_and_split_vad_segments(
            vad_seconds,
            media_duration,
            merge_gap=0.75,
            max_chunk_sec=12.0,
            pad_left=0.28,
            pad_right=0.38
        )
        before_recovery = len(asr_windows)
        asr_windows = _add_gap_recovery_windows(asr_windows, audio_data, int(sr), media_duration, max_gap_chunk=10.0)
        logs.append(
            f"🗣️ VAD 原始段数: {len(vad_seconds)}；基础 ASR 小段数: {before_recovery}；补洞后 ASR 小段数: {len(asr_windows)}"
        )

        if not asr_windows:
            return [], "", "\n".join(logs + ["⚠️ 没有检测到可识别的人声片段。"])

        all_segments = []
        fallback_texts = []
        total = len(asr_windows)
        for idx, (start_sec, end_sec) in enumerate(asr_windows, start=1):
            start_i = max(0, int(round(start_sec * sr)))
            end_i = min(len(audio_data), int(round(end_sec * sr)))
            if end_i <= start_i + int(0.12 * sr):
                continue
            chunk_audio = audio_data[start_i:end_i]
            tmp_chunk = os.path.join(LOCAL_TMP_DIR, f"asr_vad_chunk_{os.getpid()}_{int(time.time()*1000)}_{idx}.flac")
            tmp_chunks.append(tmp_chunk)
            try:
                sf.write(tmp_chunk, chunk_audio, int(sr), format="FLAC", subtype="PCM_16")
            except TypeError:
                sf.write(tmp_chunk, chunk_audio, int(sr), format="FLAC")

            segs, fallback, lg = transcribe_audio_file_direct(
                tmp_chunk, api_url, api_key, api_model, asr_mode, local_model_name, local_language
            )
            if idx == 1 or idx == total or idx % 20 == 0:
                logs.append(f"第 {idx}/{total} 段 {start_sec:.2f}-{end_sec:.2f}s: {len(segs)} 条")

            if segs:
                chunk_len = max(0.01, end_sec - start_sec)
                for seg in segs:
                    txt = _clean_subtitle_text(seg.get("text", ""))
                    if not txt:
                        continue
                    rs = max(0.0, float(seg.get("start", 0.0)))
                    re = max(0.0, float(seg.get("end", 0.0)))
                    # 有些 ASR 对短音频返回的 end 会超界，必须限制在当前 VAD 窗口内。
                    rs = min(rs, chunk_len)
                    re = min(re, chunk_len)
                    ss = start_sec + rs
                    ee = start_sec + re
                    # 如果 ASR 时间轴异常，回退到 VAD 窗口。
                    if ee <= ss + 0.08:
                        ss, ee = start_sec, end_sec
                    all_segments.append({"start": ss, "end": ee, "text": txt})
            elif fallback:
                txt = _clean_subtitle_text(fallback)
                if txt:
                    fallback_texts.append(txt)
                    all_segments.append({"start": start_sec, "end": end_sec, "text": txt})

        all_segments.sort(key=lambda x: (x["start"], x["end"]))
        cleaned = []
        last_end = -1.0
        last_text = ""
        for seg in all_segments:
            text = _clean_subtitle_text(seg.get("text", ""))
            s0 = max(0.0, float(seg.get("start", 0.0)))
            e0 = min(media_duration, float(seg.get("end", 0.0)))
            if not text or e0 <= s0 + 0.08:
                continue
            # 去掉同一时间附近的重复识别。
            if text == last_text and abs(s0 - last_end) < 0.6:
                continue
            # 不强行把后一句推到上一句结束之后；允许自然空隙，但避免重叠。
            if cleaned and s0 < cleaned[-1]["end"]:
                s0 = cleaned[-1]["end"] + 0.02
                if e0 <= s0 + 0.08:
                    continue
            cleaned.append({"start": s0, "end": e0, "text": text})
            last_text = text
            last_end = e0

        logs.append(f"✅ VAD 对齐 ASR 完成：生成字幕段 {len(cleaned)} 条")
        return cleaned, "\n".join(fallback_texts), "\n".join(logs)

    except Exception as e:
        return [], "", f"❌ VAD 对齐字幕识别异常: {str(e)}"
    finally:
        for path in tmp_chunks:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
        try:
            if os.path.exists(tmp_full_audio):
                os.remove(tmp_full_audio)
        except Exception:
            pass

# ================= 最终修复覆盖：AI Engine/独立字幕 SRT 不再使用 VAD 对齐 =================
# 原因：VAD 对齐会漏掉未被 VAD 判定的人声，导致 SRT 出现断层。
# 新策略：字幕只做纯 ASR，优先使用 word-level timestamps；LLM 只做安全纠错，不改时间轴。

def _extract_json_from_text(text):
    """
    更稳的 JSON 提取：
    - 兼容 ```json ... ```；
    - 兼容前后有说明文字；
    - 兼容模型返回多个 JSON 段时只取第一个有效 JSON；
    - 避免旧版 cleaned[start:last] 在多个 JSON 拼接时触发 Extra data。
    """
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("模型没有返回内容")

    # 去掉 markdown fence，但保留内部内容。
    cleaned = raw.replace("```json", "```").replace("```JSON", "```").strip()
    candidates = []
    if "```" in cleaned:
        parts = cleaned.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("[") or part.startswith("{"):
                candidates.append(part)
    candidates.append(cleaned)

    decoder = json.JSONDecoder()
    last_error = None
    for cand in candidates:
        # 先直接解析。
        try:
            return json.loads(cand)
        except Exception as e:
            last_error = e

        # 从每个 [ 或 { 开始尝试 raw_decode，成功就返回第一个完整 JSON。
        for i, ch in enumerate(cand):
            if ch not in "[{":
                continue
            try:
                obj, _end = decoder.raw_decode(cand[i:])
                return obj
            except Exception as e:
                last_error = e
                continue

    raise ValueError(f"模型返回里找不到可解析 JSON: {last_error}")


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

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=9191,
        # Gradio 只能返回当前工作目录、/tmp 或 allowed_paths 里的文件。
        # YouTube 简介模块会把 md 文件写到成品视频目录，例如：
        # /mnt/nas_videos/成品视频/第16期/..._YouTube简介.md
        # 所以这里必须把成品目录也加入 allowed_paths，否则文件已经生成成功，
        # 但前端下载组件会报 InvalidPathError。
        allowed_paths=[NAS_OUTPUT_DIR, NAS_INPUT_DIR, SRT_DIR, FINISHED_VIDEO_ROOT, "/mnt/nas_videos"]
    )
