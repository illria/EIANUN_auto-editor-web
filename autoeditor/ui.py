"""Gradio 界面与事件绑定（demo）。"""
from __future__ import annotations

import os

import gradio as gr


from .asr import (
    MODAL_ASR_APP_NAME,
    MODAL_ASR_FUNCTION_NAME,
    MODAL_ASR_MODE_AUTO,
    MODAL_ASR_MODE_FORCE,
)
from .config import (
    ASR_AUTO_API_MAX_DURATION_SEC,
    ASR_AUTO_API_MAX_FILE_MB,
    FINISHED_VIDEO_ROOT,
    LLM_PROVIDER_CHOICES,
    LOCAL_ASR_DEFAULT_MODEL,
    NAS_INPUT_DIR,
    llm_url_preview_text,
    load_config,
    save_config,
    save_llm_config,
)
from .llm import (
    test_llm_connectivity,
)
from .pipeline import (
    generate_standalone_srt,
    generate_standalone_srt_batch_modal,
    run_ai_analysis,
)
from .render import (
    generate_preview,
    get_available_video_codecs,
    get_default_video_codec,
    run_auto_editor,
)
from .srt import (
    get_srt_video_list,
)
from .tasks import (
    cancel_background_job,
    refresh_background_job_status,
    refresh_background_job_status_light,
    start_ai_export_background,
    start_regenerate_srt_background,
)
from .util import (
    make_progress_html,
)
from .youtube import (
    IMAGE_API_MODE_CHOICES,
    TITLE_AUDIENCE_TYPE_CHOICES,
    TITLE_SEARCH_PROVIDER_CHOICES,
    TITLE_SEARCH_SCOPE_CHOICES,
    TITLE_STRENGTH_CHOICES,
    TITLE_TECH_DENSITY_CHOICES,
    draft_cover_plan_from_srt,
    generate_blog_copy_from_title,
    generate_thumbnail_image,
    generate_youtube_metadata_from_srt,
    generate_youtube_title_candidates,
    image_url_preview_text,
    list_youtube_srt_files,
    refine_cover_prompt_with_llm,
    save_cover_llm_config,
    save_image_config,
    save_title_llm_config,
    save_title_search_config,
    select_cover_prompt_candidate,
    select_youtube_title_candidate,
    test_image_connectivity,
    test_title_search_api,
    title_search_preview_text,
)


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
            with gr.Row():
                refresh_job_btn = gr.Button("🔄 刷新/恢复后台任务进度", size="sm")
                cancel_job_btn = gr.Button("⏹ 取消当前后台任务", size="sm", variant="stop")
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

    cancel_job_btn.click(
        fn=cancel_background_job,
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
