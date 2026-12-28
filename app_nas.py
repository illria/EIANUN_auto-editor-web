"""EIANUN Auto-Editor Web 入口。

界面和事件绑定在 autoeditor/ui.py（导入时构建 demo）；
配置在 autoeditor/config.py（路径均可用环境变量覆盖）；
其余模块见 autoeditor/__init__.py 的说明。

运行：venv/bin/python app_nas.py
"""
import os

import gradio as gr

from autoeditor.config import (
    NAS_INPUT_DIR,
    NAS_OUTPUT_DIR,
    SRT_DIR,
    FINISHED_VIDEO_ROOT,
    NAS_ROOT,
)
from autoeditor.ui import demo

# NAS 上的大文件（MP4/ZIP）必须当静态文件直接流式提供：
# 否则 Gradio 的 File 输出会先 hash + 复制整份文件到缓存（在事件循环线程里同步读盘），
# NAS 慢的时候整个服务会被这一个点击卡死。
gr.set_static_paths([NAS_OUTPUT_DIR, NAS_INPUT_DIR, SRT_DIR, FINISHED_VIDEO_ROOT, NAS_ROOT])

if __name__ == "__main__":
    # Gradio 只能返回当前工作目录、/tmp 或 allowed_paths 里的文件。
    # YouTube 简介模块会把 md 文件写到成品视频目录，
    # 所以这里必须把成品目录也加入 allowed_paths，否则文件已经生成成功，
    # 但前端下载组件会报 InvalidPathError。
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("AUTOEDITOR_PORT", "9191")),
        allowed_paths=[NAS_OUTPUT_DIR, NAS_INPUT_DIR, SRT_DIR, FINISHED_VIDEO_ROOT, NAS_ROOT],
    )
