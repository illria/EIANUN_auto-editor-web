"""
Modal GPU faster-whisper worker for Auto-Editor NAS.

Deploy once:
    python -m pip install -U modal
    python -m modal setup
    modal deploy modal_asr_worker.py

The NAS Gradio app calls the deployed function by name:
    app name: auto-editor-modal-asr
    function: transcribe_audio_bytes
"""

import os
import tempfile
import time
from typing import Optional

import modal

APP_NAME = os.environ.get("MODAL_ASR_APP_NAME", "auto-editor-modal-asr")
CACHE_DIR = "/cache/huggingface"

# Persistent model cache. First run downloads the model; later runs reuse it.
model_cache = modal.Volume.from_name("auto-editor-whisper-cache", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "faster-whisper==1.1.1",
        "huggingface-hub>=0.23.0",
        "requests>=2.32.0",
        "certifi>=2024.0.0",
    )
)

app = modal.App(APP_NAME)
_MODEL_CACHE = {}


def _load_model(model_name: str):
    from faster_whisper import WhisperModel

    model_name = (model_name or "small").strip()
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    started = time.time()
    model = WhisperModel(
        model_name,
        device="cuda",
        compute_type="float16",
        download_root=CACHE_DIR,
    )
    _MODEL_CACHE[model_name] = model
    try:
        model_cache.commit()
    except Exception:
        pass
    print(f"Loaded faster-whisper model={model_name} in {time.time() - started:.1f}s")
    return model


@app.function(
    image=image,
    gpu=["L4", "A10", "L40S"],
    volumes={CACHE_DIR: model_cache},
    timeout=3600,
    max_containers=2,
    scaledown_window=60,
)
def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "audio.flac",
    model_name: str = "small",
    language: Optional[str] = "zh",
    beam_size: int = 1,
    vad_filter: bool = True,
):
    """Transcribe a 16kHz mono FLAC/WAV/MP3 audio payload and return JSON-serializable segments."""
    started = time.time()
    suffix = os.path.splitext(filename or "audio.flac")[1] or ".flac"
    tmp_path = None

    try:
        model = _load_model(model_name)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(audio_bytes)
            tmp_path = f.name

        kwargs = {
            "beam_size": int(beam_size or 1),
            "vad_filter": bool(vad_filter),
            "vad_parameters": {"min_silence_duration_ms": 500},
            "condition_on_previous_text": False,
            "word_timestamps": True,
        }
        if language and language != "auto":
            kwargs["language"] = language

        segments_gen, info = model.transcribe(tmp_path, **kwargs)

        segments = []
        words = []
        full_text_parts = []
        for seg in segments_gen:
            text = str(getattr(seg, "text", "") or "").strip()
            start = float(getattr(seg, "start", 0.0) or 0.0)
            end = float(getattr(seg, "end", 0.0) or 0.0)
            if text and end > start:
                segments.append({"start": start, "end": end, "text": text})
                full_text_parts.append(text)
            for w in getattr(seg, "words", None) or []:
                wt = str(getattr(w, "word", "") or "").strip()
                ws = float(getattr(w, "start", 0.0) or 0.0)
                we = float(getattr(w, "end", 0.0) or 0.0)
                if wt and we > ws:
                    words.append({"start": ws, "end": we, "word": wt})

        return {
            "ok": True,
            "segments": segments,
            "words": words,
            "text": " ".join(full_text_parts).strip(),
            "meta": {
                "model": model_name,
                "language": getattr(info, "language", "unknown"),
                "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
                "duration": float(getattr(info, "duration", 0.0) or 0.0),
                "elapsed": time.time() - started,
                "device": "cuda",
                "compute_type": "float16",
            },
        }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
            "segments": [],
            "words": [],
            "text": "",
            "meta": {"elapsed": time.time() - started},
        }
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.local_entrypoint()
def main(audio_path: str = "", model_name: str = "small", language: str = "zh"):
    """Optional one-file smoke test: modal run modal_asr_worker.py --audio-path test.flac"""
    if not audio_path:
        print("No audio_path provided. Deploy with: modal deploy modal_asr_worker.py")
        return
    with open(audio_path, "rb") as f:
        result = transcribe_audio_bytes.remote(
            f.read(),
            filename=os.path.basename(audio_path),
            model_name=model_name,
            language=None if language == "auto" else language,
        )
    print(result)
