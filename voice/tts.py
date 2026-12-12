"""Queued text-to-speech playback with network and local fallbacks.

One background worker thread speaks messages in order. Generated audio is cached
under logs/tts_cache so repeated phrases ("Co-pilot ready", "Stopped") play instantly
and no temporary file ever needs deleting (Windows keeps played files locked).
"""

import asyncio
import hashlib
import logging
import os
import queue
import threading
import wave
from pathlib import Path

import numpy as np

logger = logging.getLogger("boot_to_browser")
_voice_queue: queue.Queue[tuple[str, bool, threading.Event | None]] = queue.Queue()
_stop_requested = threading.Event()
_playback_lock = threading.Lock()
_worker_started = False
_worker_lock = threading.Lock()
_pyttsx3_engine: object | None = None
CACHE_DIR = Path("logs") / "tts_cache"


def _ensure_mixer() -> object:
    """Initialize pygame mixer for audio playback."""
    import pygame

    if not pygame.mixer.get_init():
        pygame.mixer.init(frequency=22050, size=-16, channels=1)
    return pygame


def _play_file(path: str) -> bool:
    """Play an audio file until completion or stop request."""
    # Stop may have been pressed while the audio was still being downloaded.
    if _stop_requested.is_set():
        return False
    pygame = _ensure_mixer()
    try:
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            if _stop_requested.is_set():
                pygame.mixer.music.stop()
                return False
            pygame.time.wait(20)
        return not _stop_requested.is_set()
    except Exception:
        logger.exception("Could not play TTS audio")
        return False
    finally:
        # Release the file handle so Windows does not keep the file locked.
        try:
            pygame.mixer.music.unload()
        except Exception:
            pass


def _edge_speech(text: str, target: Path) -> bool:
    """Generate speech with edge-tts and save it as an MP3."""
    try:
        import edge_tts

        voice = os.getenv("TTS_VOICE", "en-IN-NeerjaNeural")
        partial = target.with_suffix(".part")

        async def _save() -> None:
            communicate = edge_tts.Communicate(text, voice)
            await communicate.save(str(partial))

        asyncio.run(_save())
        if partial.is_file() and partial.stat().st_size > 0:
            partial.replace(target)
            return True
        return False
    except Exception:
        logger.warning("edge-tts failed; using local fallback")
        return False


def _piper_speech(text: str, target: Path) -> bool:
    """Use a local Piper ONNX model when one exists in models/."""
    model_files = list(Path("models").glob("*.onnx"))
    if not model_files:
        return False

    try:
        from piper.voice import PiperVoice

        voice = PiperVoice.load(str(model_files[0]))
        with wave.open(str(target), "wb") as wav_file:
            if hasattr(voice, "synthesize_wav"):
                voice.synthesize_wav(text, wav_file)
            else:
                voice.synthesize(text, wav_file)
        return target.is_file() and target.stat().st_size > 0
    except Exception:
        logger.warning("piper-tts fallback failed")
        return False


def _pyttsx3_speech(text: str) -> bool:
    """Speak directly with the offline pyttsx3 engine."""
    global _pyttsx3_engine
    try:
        import pyttsx3

        _pyttsx3_engine = pyttsx3.init()
        engine = _pyttsx3_engine
        engine.say(text)
        engine.runAndWait()
        return True
    except Exception:
        logger.exception("pyttsx3 fallback failed")
        return False


def _cache_path(text: str, suffix: str) -> Path:
    """Return the cache file for a phrase and voice."""
    voice = os.getenv("TTS_VOICE", "en-IN-NeerjaNeural")
    digest = hashlib.sha1(f"{voice}|{text}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"{digest}{suffix}"


def _speak_now(text: str) -> None:
    """Synthesize (or reuse cached audio) and play one message."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mp3_path = _cache_path(text, ".mp3")
    wav_path = _cache_path(text, ".wav")

    if mp3_path.is_file() or _edge_speech(text, mp3_path):
        _play_file(str(mp3_path))
    elif wav_path.is_file() or _piper_speech(text, wav_path):
        _play_file(str(wav_path))
    elif not _stop_requested.is_set():
        _pyttsx3_speech(text)


def _worker() -> None:
    """Process queued speech messages sequentially; never exits on errors."""
    while True:
        text, _blocking, completion = _voice_queue.get()
        try:
            with _playback_lock:
                _stop_requested.clear()
                print(text)
                _speak_now(text)
        except Exception:
            logger.exception("Speech worker error")
        finally:
            if completion is not None:
                completion.set()
            _voice_queue.task_done()


def _ensure_worker() -> None:
    """Start the queue worker once."""
    global _worker_started
    with _worker_lock:
        if not _worker_started:
            _worker_started = True
            threading.Thread(target=_worker, daemon=True).start()


def speak(text: str, blocking: bool = True) -> None:
    """Queue a spoken message, optionally waiting for playback."""
    logger.info("tts: %s", text)
    _ensure_worker()
    completion = threading.Event() if blocking else None
    _voice_queue.put((text, blocking, completion))
    if completion is not None:
        completion.wait()


def wait_until_quiet(timeout: float = 15.0) -> None:
    """Wait until all queued speech has finished (or timeout)."""
    done = threading.Event()

    def _join() -> None:
        _voice_queue.join()
        done.set()

    threading.Thread(target=_join, daemon=True).start()
    done.wait(timeout)


def stop_speaking() -> None:
    """Immediately stop playback and clear queued messages."""
    _stop_requested.set()
    try:
        _ensure_mixer().mixer.music.stop()
    except Exception:
        pass

    if _pyttsx3_engine is not None:
        try:
            _pyttsx3_engine.stop()
        except Exception:
            pass

    while True:
        try:
            _text, _blocking, completion = _voice_queue.get_nowait()
        except queue.Empty:
            break
        # Release any thread waiting on this message, or it would hang forever.
        if completion is not None:
            completion.set()
        _voice_queue.task_done()


def play_chime() -> None:
    """Play a short two-tone chime generated in memory (no audio file needed)."""
    try:
        pygame = _ensure_mixer()
        sample_rate = 22050
        tones = []
        for frequency in (660, 880):
            times = np.arange(int(sample_rate * 0.12), dtype=np.float32)
            tones.append(np.sin(2 * np.pi * frequency * times / sample_rate))
        samples = np.concatenate(tones) * 0.25
        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        channels = pygame.mixer.get_init()[2]
        if channels == 2:
            pcm16 = np.repeat(pcm16, 2)
        sound = pygame.mixer.Sound(buffer=pcm16.tobytes())
        sound.play()
        pygame.time.wait(int(len(samples) / sample_rate * 1000))
    except Exception:
        logger.exception("Could not play chime")
