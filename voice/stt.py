"""Microphone speech-to-text using a cached Faster-Whisper model."""

import logging
import os
import time
from typing import Any

from voice.vad import record

logger = logging.getLogger("boot_to_browser")
_model: Any | None = None


def _get_model() -> Any:
    """Load the Faster-Whisper model once and cache it.

    WHISPER_DEVICE=cpu (default) works everywhere. WHISPER_DEVICE=cuda uses an NVIDIA GPU
    and needs CUDA 12 + cuDNN 9 installed; if loading fails we fall back to the CPU.
    """
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        model_size = os.getenv("WHISPER_MODEL", "base")
        device = os.getenv("WHISPER_DEVICE", "cpu").lower()
        if device == "cuda":
            try:
                _model = WhisperModel(model_size, device="cuda", compute_type="float16")
                logger.info("Whisper %s loaded on GPU", model_size)
                return _model
            except Exception:
                logger.exception("Could not load Whisper on GPU; using CPU")
        _model = WhisperModel(model_size, device="cpu", compute_type="int8")
        logger.info("Whisper %s loaded on CPU", model_size)
    return _model


def preload() -> None:
    """Load the speech model now, so the first command is not slow."""
    _get_model()


def listen() -> str:
    """Record audio, transcribe it, and return stripped text or an empty string."""
    recording_started = time.perf_counter()
    audio = record()
    logger.info(
        "voice.recording_ms=%d",
        round((time.perf_counter() - recording_started) * 1000),
    )

    if getattr(audio, "size", 0) == 0:
        return ""

    transcription_started = time.perf_counter()
    segments, _ = _get_model().transcribe(audio, vad_filter=True)
    text = " ".join(segment.text for segment in segments).strip()
    logger.info(
        "voice.transcription_ms=%d",
        round((time.perf_counter() - transcription_started) * 1000),
    )
    return text


def listen_push_to_talk(key: str = "f9") -> str:
    """Wait for a key press, then listen through the microphone."""
    import keyboard

    keyboard.wait(key)
    return listen()
