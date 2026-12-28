"""对话大模型调用：JSON 解析、智能剪辑（keep/drop）、字幕安全润色、LLM 连通性测试。"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests


from .config import (
    detect_llm_provider,
    log,
    resolve_llm_endpoint,
)
from .util import (
    _clean_subtitle_text,
    _strip_for_subtitle_compare,
)


# LLM 分批请求的并发度：默认 3，可用 AUTOEDITOR_LLM_CONCURRENCY 调整（1 = 串行）
LLM_MAX_CONCURRENCY = max(1, min(8, int(os.environ.get("AUTOEDITOR_LLM_CONCURRENCY", "3") or 3)))


def _run_batches_with_concurrency(batches, fn, max_workers=None):
    """有限并发执行 LLM 批次，结果按批次原顺序返回。

    - 1 个批次或并发度为 1 时直接串行（保持旧行为）；
    - 线程池 + ex.map 保证结果顺序与输入一致，决策/字幕合并顺序不变。
    """
    batches = list(batches)
    if not batches:
        return []
    workers = min(int(max_workers or LLM_MAX_CONCURRENCY), len(batches))
    if workers <= 1:
        return [fn(b) for b in batches]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="llm-batch") as ex:
        return list(ex.map(fn, batches))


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

    clip_batches = list(batch_items(candidates, batch_size))
    if LLM_MAX_CONCURRENCY > 1 and len(clip_batches) > 1:
        log(f"智能剪辑 LLM 并发请求: {min(LLM_MAX_CONCURRENCY, len(clip_batches))} 并发 / {len(clip_batches)} 批")
    _run_batches_with_concurrency(clip_batches, _call_clip_batch)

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

    polish_batches = list(batch_items(original, batch_size))
    if LLM_MAX_CONCURRENCY > 1 and len(polish_batches) > 1:
        log(f"字幕纠错 LLM 并发请求: {min(LLM_MAX_CONCURRENCY, len(polish_batches))} 并发 / {len(polish_batches)} 批")
    polish_results = _run_batches_with_concurrency(polish_batches, _call_polish_batch)
    for updates, changed, rejected, skipped, failed in polish_results:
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
