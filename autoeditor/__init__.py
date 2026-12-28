"""EIANUN Auto-Editor Web 的模块包。

模块划分：
- config      路径/环境变量配置、日志、API 配置读写、LLM 端点解析
- timeline    时间轴换算、XML 帧率、片段合并（纯函数）
- srt         字幕文本清洗、SRT 读写
- asr         语音识别（API / 本地 faster-whisper / Modal GPU）
- llm         对话大模型调用、智能剪辑、字幕润色
- xml_export  FCP7 XML 生成 / 解析
- render      FFmpeg 渲染、编码器探测
- youtube     YouTube 简介 / 标题 / 博客 / 封面
- pipeline    串联 ASR→剪辑→导出 的主流程
- tasks       后台任务队列、持久化状态、取消
- util        通用小工具（进度条 HTML 等）
- ui          Gradio 界面与事件绑定
"""
