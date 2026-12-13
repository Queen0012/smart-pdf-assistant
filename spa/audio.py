"""Transcription vocale locale (faster-whisper, CPU). Optionnelle."""

from __future__ import annotations

import io
import wave
from functools import lru_cache

from .config import settings


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel

    # Téléchargé depuis Hugging Face au premier usage puis mis en cache.
    return WhisperModel(
        settings.whisper_model,
        device="cpu",
        compute_type="int8",
        download_root=str(settings.data_dir / "whisper"),
    )


def pcm16_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def transcribe(wav_bytes: bytes) -> str:
    segments, _info = _model().transcribe(io.BytesIO(wav_bytes), vad_filter=True, beam_size=1)
    return " ".join(s.text.strip() for s in segments).strip()
