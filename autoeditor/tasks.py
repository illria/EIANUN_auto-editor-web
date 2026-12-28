"""后台任务：持久化状态、单 worker 任务队列（可取消）、后台导出入口。"""
from __future__ import annotations

import json
import os
import threading
import uuid

import gradio as gr

from collections import deque as _deque

from .config import (
    RUNTIME_DIR,
    get_ai_export_path,
    log,
)
from .pipeline import (
    regenerate_srt_from_existing_export,
    run_ai_analysis,
)
from .util import (
    JobCancelled,
    atomic_write_json,
    make_progress_html,
    now_text,
)


JOB_STATE_FILE = os.path.join(RUNTIME_DIR, "autoeditor_current_job.json")


JOB_LOG_FILE = os.path.join(RUNTIME_DIR, "autoeditor_current_job.log")


JOB_LOCK = threading.Lock()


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
    """兼容 gr.Progress 的最小进度对象，把进度写入 JSON 文件。

    传入 cancel_event 后，每次进度回调都会先检查取消标记，
    已取消则抛 JobCancelled，让上层在下一个检查点立刻中止。
    """

    def __init__(self, job_id, cancel_event=None):
        self.job_id = job_id
        self.cancel_event = cancel_event

    def __call__(self, value=None, desc=None, *args, **kwargs):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise JobCancelled(f"任务 {self.job_id} 已取消")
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


class JobQueue:
    """单 worker 的 FIFO 任务队列（AI 导出 / SRT 后台任务共用）。

    - submit(job_id, fn)：fn(cancel_event) 由队列线程串行执行；
    - cancel(job_id=None)：给当前任务置取消标记，并清空尚未开始的排队任务；
    - is_busy() / current_job_id() / pending_count()：查询状态。
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._pending = _deque()
        self._current_job_id = None
        self._current_cancel = None
        self._thread = None

    def _ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._worker, daemon=True, name="autoeditor-job-queue"
            )
            self._thread.start()

    def submit(self, job_id, fn):
        with self._cond:
            self._pending.append((job_id, fn))
            self._cond.notify_all()
        self._ensure_thread()

    def _worker(self):
        while True:
            with self._cond:
                while not self._pending:
                    self._cond.wait()
                job_id, fn = self._pending.popleft()
                cancel_event = threading.Event()
                self._current_job_id = job_id
                self._current_cancel = cancel_event
            try:
                fn(cancel_event)
            except JobCancelled:
                pass  # worker 自己负责把状态写成 cancelled
            except Exception as e:
                log(f"后台任务队列线程异常 job_id={job_id}: {e}")
            finally:
                with self._cond:
                    self._current_job_id = None
                    self._current_cancel = None

    def is_busy(self):
        with self._cond:
            return self._current_job_id is not None or bool(self._pending)

    def current_job_id(self):
        with self._cond:
            return self._current_job_id

    def pending_count(self):
        with self._cond:
            return len(self._pending)

    def is_running(self, job_id):
        with self._cond:
            return self._current_job_id == job_id

    def cancel(self, job_id=None):
        """取消当前任务（job_id 为空或匹配），并清理排队任务。返回被取消的 job_id 列表。"""
        cancelled = []
        with self._cond:
            if self._current_job_id and (job_id is None or job_id == self._current_job_id):
                if self._current_cancel is not None:
                    self._current_cancel.set()
                cancelled.append(self._current_job_id)
            if job_id is None:
                cancelled.extend(jid for jid, _ in self._pending)
                self._pending.clear()
            else:
                kept = _deque()
                for jid, fn in self._pending:
                    if jid == job_id:
                        cancelled.append(jid)
                    else:
                        kept.append((jid, fn))
                self._pending = kept
        return cancelled


JOB_QUEUE = JobQueue()


def _safe_path_exists(path, timeout=2.0):
    """带超时的 os.path.exists。

    NAS（CIFS）卡住时 os.path.exists 会无限期停在 D 状态，把 Gradio 的队列线程堵死，
    整个页面看起来就「卡死」了。这里放到守护线程里检查，超时按不存在处理。
    """
    if not path:
        return False
    result = {"exists": False}

    def _check():
        try:
            result["exists"] = os.path.exists(path)
        except Exception:
            result["exists"] = False

    t = threading.Thread(target=_check, daemon=True, name="path-exists-check")
    t.start()
    t.join(timeout)
    return bool(result["exists"]) if not t.is_alive() else False


def job_state_to_outputs(state=None, empty_updates=False, check_file=True):
    """把持久化任务状态转换成 Gradio 输出。

    check_file=False（5 秒自动轮询用）：完全不碰 NAS 文件做存在性检查，
    避免 CIFS 卡住时把轮询线程堵死。
    """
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
    if state.get("status") == "running" and not JOB_QUEUE.is_running(state.get("job_id")):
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

    status_label = {
        "running": "运行中",
        "done": "已完成",
        "error": "失败",
        "cancelled": "已取消",
    }.get(status, status)

    header = (
        f"任务状态: {status_label}\n"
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

    if check_file and file_path and _safe_path_exists(file_path):
        return text, file_path, html

    return text, gr.update(), html


def refresh_background_job_status():
    # 手动刷新：完成后会把文件放到下载区。
    return job_state_to_outputs(empty_updates=True, check_file=True)


def refresh_background_job_status_light():
    # 自动轮询：只更新文字和进度条，不反复把 ZIP/MP4 文件塞进 File 组件。
    # 更不能在这里碰 NAS（os.path.exists 在 CIFS 卡住时会永久阻塞，堵死整个队列）。
    state = load_job_state()
    if not state:
        return gr.update(), gr.update(), gr.update()

    text, _file_value, html = job_state_to_outputs(state, check_file=False)
    return text, gr.update(), html


def cancel_background_job():
    """取消当前后台任务（AI 导出 / SRT 任务）。取消在下一个检查点生效，FFmpeg 会立即终止。"""
    cancelled = JOB_QUEUE.cancel()
    state = load_job_state() or {}

    if not cancelled:
        text = "当前没有正在运行或排队的后台任务。"
        return text, gr.update(), make_progress_html(int(state.get("percent", 0) or 0),
                                                     state.get("title") or "后台任务", text)

    if state.get("job_id") in cancelled and state.get("status") == "running":
        state["detail"] = (
            (state.get("detail") or "").rstrip()
            + "\n\n⏹ 已收到取消请求，任务会在下一个检查点停止（FFmpeg 会立即终止）。"
        )
        save_job_state(state)

    text = "⏹ 已发送取消请求，等待后台任务停止…\n\n" + str(state.get("detail") or "")
    return text, gr.update(), make_progress_html(int(state.get("percent", 0) or 0),
                                                 state.get("title") or "正在取消", text)


def start_ai_export_background(v, ml, mr, vt, w, h, ar, gx, gs, gm, gz, au, ak, am, mode, lm, lang, bg, vc, ac, smart_clip, smart_mode, polish_srt, llm_url, llm_key, llm_model, llm_provider, srt_polish_level, llm_clip_batch_size, llm_srt_batch_size):
    """
    后台启动按勾选项执行的 AI 导出。
    浏览器切换/刷新不会影响任务；进度写入本地 /opt/auto-editor-web/runtime/autoeditor_current_job.json。
    """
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

    # 队列里已有任务在跑/排队：直接显示当前状态（不重复提交）
    if JOB_QUEUE.is_busy():
        busy_state = load_job_state()
        if busy_state and busy_state.get("status") == "running":
            return job_state_to_outputs(busy_state)
        return (
            "⏳ 后台队列里还有任务在执行，请等它完成或点击「⏹ 取消当前后台任务」。",
            gr.update(),
            make_progress_html(0, "队列忙", "后台队列里还有任务在执行。")
        )

    existing = load_job_state()
    if existing and existing.get("status") == "running":
        # 队列空闲但状态文件还是 running：服务重启 / 异常退出留下的残留状态
        existing["status"] = "error"
        existing["title"] = "上一次后台任务已中断"
        existing["detail"] = (
            "检测到状态文件里还有 running 任务，但当前任务队列里没有活动任务。\n"
            "这通常是服务重启、浏览器断开、或上一次任务异常退出后遗留的状态。\n"
            "现在会允许启动新的导出任务。"
        )
        existing["result_text"] = existing["detail"]
        save_job_state(existing)

    job_id = uuid.uuid4().hex[:12]
    os.path.splitext(v)[0]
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

    def worker(cancel_event):
        progress = PersistentProgress(job_id, cancel_event)
        try:
            log(f"========== background AI export started job_id={job_id} ==========")
            update_job_state(job_id, percent=2, title="后台 AI 导出运行中", detail="任务已进入后台线程。", status="running")
            result = run_ai_analysis(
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

            # 结构化判断成败：看 AnalysisResult 的 ok / xml_ok / mp4_ok / srt_ok，
            # 不再去匹配「✅ AI XML 生成成功」这类中文提示语。
            status = result.text if hasattr(result, "text") else str(result)
            path = result.path if hasattr(result, "path") else None
            ok = bool(getattr(result, "ok", False))
            xml_ok = (not gx) or bool(getattr(result, "xml_ok", False))
            mp4_ok = (not gm) or bool(getattr(result, "mp4_ok", False))
            srt_ok = (not gs) or bool(getattr(result, "srt_ok", False))

            # SRT 失败通常是 API/本地 ASR 网络或模型问题；只要 XML/MP4 已按勾选项成功，
            # 不把整个任务标成 error，而是标成“完成但有警告”。
            failed = (not ok) or (not xml_ok) or (not mp4_ok) or ((not gx) and (not gm) and (not srt_ok))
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
        except JobCancelled:
            msg = "⏹ 任务已被用户取消。已生成的文件仍保留在 /mnt/nas_videos/output。"
            log(f"========== background AI export cancelled job_id={job_id} ==========")
            update_job_state(job_id, percent=100, title="AI 导出已取消", detail=msg,
                             status="cancelled", file_path=None, result_text=msg)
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

    JOB_QUEUE.submit(job_id, worker)
    return job_state_to_outputs(initial_state)


def start_regenerate_srt_background(v, au, ak, am, mode, lm, lang, polish_srt_enabled, llm_url, llm_key, llm_model, llm_provider, polish_existing_only, srt_polish_level, llm_srt_batch_size):
    """后台只重新生成/润色 SRT，不重新跑 VAD、智能剪辑或 MP4 渲染。"""
    if not v or "❌" in v or "📂" in v:
        return (
            "❌ 请先选择一个有效视频文件。",
            gr.update(),
            make_progress_html(0, "未开始", "请选择有效视频文件。")
        )

    if JOB_QUEUE.is_busy():
        busy_state = load_job_state()
        if busy_state and busy_state.get("status") == "running":
            return job_state_to_outputs(busy_state)
        return (
            "⏳ 后台队列里还有任务在执行，请等它完成或点击「⏹ 取消当前后台任务」。",
            gr.update(),
            make_progress_html(0, "队列忙", "后台队列里还有任务在执行。")
        )

    existing = load_job_state()
    if existing and existing.get("status") == "running":
        existing["status"] = "error"
        existing["title"] = "上一次后台任务已中断"
        existing["detail"] = "检测到遗留 running 状态，但当前任务队列里没有活动任务；允许启动新的 SRT 任务。"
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

    def worker(cancel_event):
        progress = PersistentProgress(job_id, cancel_event)
        try:
            log(f"========== background SRT regenerate started job_id={job_id} ==========")
            update_job_state(job_id, percent=2, title="后台 SRT 任务运行中", detail="正在复用已有导出文件。", status="running")
            result = regenerate_srt_from_existing_export(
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
            status = result.text if hasattr(result, "text") else str(result)
            path = result.path if hasattr(result, "path") else None
            failed = not bool(getattr(result, "ok", False))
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
        except JobCancelled:
            msg = "⏹ SRT 任务已被用户取消。"
            log(f"========== background SRT regenerate cancelled job_id={job_id} ==========")
            update_job_state(job_id, percent=100, title="SRT 任务已取消", detail=msg,
                             status="cancelled", file_path=None, result_text=msg)
        except Exception as e:
            err = f"❌ 后台 SRT 任务异常: {str(e)}"
            log(err)
            update_job_state(job_id, percent=100, title="SRT 任务异常", detail=err, status="error", file_path=None, result_text=err)

    JOB_QUEUE.submit(job_id, worker)
    return job_state_to_outputs(initial_state)
