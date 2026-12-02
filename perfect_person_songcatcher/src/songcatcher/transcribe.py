"""Whisper transcription of short audio windows via mlx-whisper (Apple Silicon)."""

import os
from pathlib import Path
from typing import Any

import librosa
import numpy as np

try:
    import mlx_whisper
except ImportError:  # mlx-whisper only installs on Apple Silicon Macs
    mlx_whisper = None

WHISPER_SR = 16000
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"

# The model repo is public; don't send a (possibly stale) cached HF token.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def load_audio_16k(path: Path, offset: float, duration: float) -> np.ndarray:
    audio, _ = librosa.load(
        path, sr=WHISPER_SR, mono=True, offset=offset, duration=duration
    )
    return audio


def transcribe_audio(audio: np.ndarray, **kw: Any) -> dict[str, Any]:
    # Pass decoded samples rather than a path: mlx-whisper shells out to ffmpeg
    # for paths, and we decode with libsndfile instead.
    if mlx_whisper is None:
        raise RuntimeError("Transcription needs mlx-whisper (Apple Silicon only)")
    result: dict[str, Any] = mlx_whisper.transcribe(
        audio, path_or_hf_repo=WHISPER_MODEL, **kw
    )
    return result
