"""YouTube 简介/章节、标题候选、博客大纲、封面提示词与图片生成。"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from urllib.parse import urlparse, urlunparse

import requests
import gradio as gr


from .config import (
    CONFIG_FILE,
    FINISHED_VIDEO_ROOT,
    NAS_OUTPUT_DIR,
    RUNTIME_DIR,
    SRT_DIR,
    ensure_url_scheme,
    load_config,
    resolve_llm_endpoint,
)
from .llm import (
    _compact_error_text,
    call_chat_llm_json,
    safe_int_range,
)
from .util import (
    _clean_subtitle_text,
)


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

        obj = None
        # 502/520 多半是中转站瞬时异常或请求体压力，短请求也重试两次。
        for attempt in range(1, 4):
            try:
                obj = call_chat_llm_json(llm_url, llm_key, llm_model, sys_prompt, payload, llm_provider, timeout=90)
                logs.append(f'🧠 对话大模型封面分析成功，第 {attempt}/3 次请求。')
                break
            except Exception as e:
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
