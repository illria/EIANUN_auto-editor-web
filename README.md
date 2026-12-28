# EIANUN Auto-Editor Web · 全自动粗剪调度中心

基于 [Gradio](https://gradio.app) 的视频粗剪 + 字幕 + 标题/简介/封面一体化工作台。
部署在 NAS 主机上，浏览器打开就能用：选 `/input` 里的视频 → 自动粗剪 / AI 智能剪辑 → 导出 XML / SRT / MP4 / ZIP，再顺手生成 YouTube 标题、简介章节和封面。

- 入口：`app_nas.py`；代码按职责拆成 `autoeditor/` 包（见下方「目录结构」）
- 界面：Gradio 6，默认 `0.0.0.0:9191`（`AUTOEDITOR_PORT` 可改）
- 剪辑内核：`auto-editor` + FFmpeg（支持 Intel VAAPI 硬件编码，输出帧率跟随源素材）
- 字幕：Groq / OpenAI 兼容 API、本地 faster-whisper、Modal GPU 三选一

## 功能一览

| Tab | 做什么 |
| --- | --- |
| **Controls** | 基于音频阈值（dB）的快速切割预览、生成 XML / 直接导出 |
| **🤖 AI Engine** | AI 严格度调节；API 字幕配置；字幕识别引擎（API / 本地 Whisper / Modal GPU）；对话大模型智能剪辑（keep/drop 片段）与字幕润色；按需勾选导出 XML / SRT / MP4 / ZIP；复用已导出 MP4 只重新生成字幕 |
| **📝 独立字幕生成** | 只对 `/input/srt` 目录里的音视频做字幕识别与优化，不剪辑；支持 Modal GPU 批量生成 |
| **🏷️ 视频标题生成** | 给参考素材 / 链接 / 想法，生成 10 个 YouTube 标题候选；可选 Brave 实时搜索；可继续生成博客/文案大纲 |
| **📣 成品视频简介/章节** | 读取成品 SRT，生成 YouTube 标题建议、简介、章节索引和标签，输出 `_YouTube简介.md` |
| **🖼️ 成品视频封面生成** | 先由 LLM 生成可审核的封面提示词，再调用图片模型出图（Responses image tool / gpt-image 系列） |
| **Timeline** | 导出分辨率（自动识别原片 / 自定义）与背景色 |
| **Export** | 用 auto-editor 分析剪辑点后 FFmpeg 渲染 MP4（可选编码器 / 音频编码器） |

## 目录结构

```
app_nas.py                 # 入口：from autoeditor.ui import demo; demo.launch()
autoeditor/
  config.py                # 路径/环境变量、日志、api_config 读写、LLM 端点解析
  timeline.py              # 纯函数：时间轴换算、XML 帧率、片段合并
  srt.py                   # 字幕文本清洗、SRT 读写
  asr.py                   # API / 本地 faster-whisper / Modal GPU 语音识别
  media.py                 # ffprobe 媒体信息（时长、分辨率、帧率、音轨）
  llm.py                   # 对话大模型：JSON 解析、智能剪辑、字幕润色、并发批次
  xml_export.py            # FCP7 XML 生成 / 解析
  render.py                # FFmpeg 渲染、编码器探测、进度解析
  youtube.py               # YouTube 简介/章节、标题、博客、封面
  pipeline.py              # 主流程 run_ai_analysis + 独立字幕生成
  tasks.py                 # 后台任务队列（可取消）、持久化状态
  util.py                  # 进度条 HTML、结构化结果类型等小工具
  ui.py                    # Gradio 界面与事件绑定（demo）
tests/                     # 时间轴 / XML / SRT 单元测试
modal_asr_worker.py        # Modal GPU faster-whisper worker（可选）
api_config.example.json    # 配置模板（复制成 api_config.json 后填 Key）
requirements.txt
deploy/autoeditor.service  # systemd 单元示例
```

运行时会在程序目录下生成（已在 `.gitignore` 中）：

```
api_config.json            # 所有 API 地址 / Key（页面「保存配置」写入）
runtime/                   # 后台任务状态 autoeditor_current_job.json、标题候选 md
tmp/                       # ai_vad_*.wav 等临时文件
```

## 路径 / 环境变量

所有路径都在 `autoeditor/config.py`，可用环境变量覆盖（默认值与历史部署一致）：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `AUTOEDITOR_NAS_ROOT` | `/mnt/nas_videos` | NAS 根目录 |
| `AUTOEDITOR_NAS_INPUT_DIR` | `$NAS_ROOT/input` | 待处理视频 |
| `AUTOEDITOR_NAS_OUTPUT_DIR` | `$NAS_ROOT/output` | 导出结果（`<base>_AI_EXPORT/`） |
| `AUTOEDITOR_FINISHED_VIDEO_ROOT` | `$NAS_ROOT/成品视频` | 成品视频 / 成品字幕 |
| `AUTOEDITOR_MAC_NAS_ROOT` | `/Volumes/videos` | XML pathurl 里 Mac 剪映看到的路径（NAS_ROOT → 它） |
| `AUTOEDITOR_APP_DIR` | 包目录的上一级（即 `app_nas.py` 所在目录） | 程序目录（config、runtime、tmp） |
| `AUTOEDITOR_BIN` | `$APP_DIR/venv/bin/auto-editor` | auto-editor 可执行文件 |
| `AUTOEDITOR_FFMPEG_BIN` / `AUTOEDITOR_FFPROBE_BIN` | `/usr/bin/ffmpeg` 等 | 系统 FFmpeg |
| `AUTOEDITOR_MEM_TMP_DIR` | `/dev/shm/autoeditor` | FFmpeg filter 脚本临时目录 |
| `AUTOEDITOR_VAAPI_DEVICE` / `AUTOEDITOR_VAAPI_DRIVER` | `/dev/dri/renderD128` / `iHD` | Intel 核显 VAAPI |
| `AUTOEDITOR_LLM_CONCURRENCY` | `3` | LLM 分批请求的并发度（1 = 串行，最大 8） |
| `AUTOEDITOR_PORT` | `9191` | Gradio 监听端口 |

`SRT_DIR` = `$NAS_INPUT_DIR/srt`。

## 快速开始

```bash
# 1. 系统依赖
sudo apt install -y ffmpeg python3-venv intel-media-va-driver-non-free

# 2. 虚拟环境
cd /opt/auto-editor-web
python3 -m venv venv
venv/bin/pip install -U pip
venv/bin/pip install -r requirements.txt
# 无 GPU 机器：
#   venv/bin/pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu

# 3. 配置（也可以用页面里的「永久保存」按钮生成）
cp api_config.example.json api_config.json
vi api_config.json

# 4. 启动
venv/bin/python app_nas.py
# 打开 http://<服务器IP>:9191
```

## 配置说明（`api_config.json`）

页面里各配置区的「💾 永久保存」都会写进这个文件，里面的 Key 是明文，**不要提交到 Git**。

| 字段 | 用途 |
| --- | --- |
| `url` / `model` / `key` | 字幕 ASR API（OpenAI 兼容 `/audio/transcriptions`，默认示例为 Groq `whisper-large-v3`） |
| `llm_url` / `llm_provider` / `llm_model` / `llm_key` | 对话大模型：AI 智能剪辑 + 字幕润色 |
| `llm_clip_batch_size` / `llm_srt_batch_size` | 智能剪辑、字幕纠错每次送给 LLM 的片段数 |
| `cover_llm_*` | 封面提示词 LLM |
| `title_llm_*` | 视频标题 / 博客大纲 LLM |
| `title_search_*` | 标题模块的实时搜索（Brave Search 等） |
| `image_api_mode` / `image_response_model` / `image_url` / `image_model` / `image_key` | 图片模型（默认 Responses image tool + `gpt-image-2`） |

`llm_provider` 可选：自动识别、OpenAI 兼容、Gemini 官方、Anthropic/Claude 官方、MiniMax 官方/旧版、完整 URL。

## systemd 部署

```bash
sudo cp deploy/autoeditor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now autoeditor
journalctl -u autoeditor -f
```

`deploy/autoeditor.service` 默认把 `WorkingDirectory` 和 `ExecStart` 写死为 `/opt/auto-editor-web`，如改目录记得同步改。

## Modal GPU 字幕（可选）

`modal_asr_worker.py` 是把 faster-whisper 跑在 Modal GPU 上的 worker，NAS 主程序通过函数名调用。首次部署：

```bash
venv/bin/pip install -U modal
venv/bin/modal setup          # 或 modal token new
venv/bin/modal deploy modal_asr_worker.py
```

- Modal app 名：`auto-editor-modal-asr`，函数：`transcribe_audio_bytes`
- 模型缓存 Volume：`auto-editor-whisper-cache`
- 可覆盖的环境变量：`MODAL_ASR_APP_NAME`、`MODAL_ASR_FUNCTION_NAME`、`MODAL_ASR_TIMEOUT_SEC`（默认 3600）、`MODAL_ASR_MAX_INLINE_MB`（默认 180）

在页面「字幕识别方式」里选 Modal 模式才会走它，不选不影响原有 API / 本地流程。

## 后台任务与进度

- 进度写入 `runtime/autoeditor_current_job.json`，前端每 5 秒轮询；刷新页面 / 断线不会丢。
- 只有最终产物写 NAS，状态和临时文件留在本机，避免 SMB 卡顿和 `.smbdelete` 残留。
- FFmpeg 的 filter 脚本放 `/dev/shm/autoeditor`（内存盘），不可用时回退到 `tmp/`。

## 运行测试

```bash
python3 -m unittest discover -s tests -t . -v
```

测试覆盖：时间轴换算（`map_time_to_cut` / `map_asr_segment_to_cut_ranges`）、XML 帧率换算与 XML 生成/解析（含文件名 `& <>` 转义）、SRT 写入/读取。测试会把路径环境变量指到临时目录，不会碰真实 NAS。

## 备注

- 服务默认没有登录鉴权，监听 `0.0.0.0`，只建议放在局域网内使用。
- FFmpeg 用 Intel 核显 VAAPI（`h264_vaapi`）编码，需要 `/dev/dri/renderD128` 可访问；没有核显时在「Export」里改选软编码。
- 字幕流程：原片 ASR → LLM 判断 keep/drop 片段 → 导出 MP4 → 从最终 MP4 重新识别 SRT（勾 SRT + MP4 时）→ LLM 润色字幕文本（不改时间轴）。
