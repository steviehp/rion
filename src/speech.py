"""Offline speech-to-text with sherpa-onnx + Moonshine tiny (English, int8, ~120 MB on disk, CPU).

The browser records the microphone, resamples it to 16 kHz mono and sends 16-bit PCM; this turns
it into punctuated text. The model loads once, on first use, and is shared (decoding takes a lock).
Model files: models/asr/moonshine-tiny/ (sherpa-onnx asr-models release,
sherpa-onnx-moonshine-tiny-en-int8, MIT). The streaming Zipformer en-20M was tried first and
dropped: with sherpa-onnx 2.0.4 it skips the first ~2 s of speech.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "asr" / "moonshine-tiny"
SAMPLE_RATE = 16000
MAX_SECONDS = 120
CHUNK_SECONDS = 25          # Moonshine is trained on short clips: long recordings go in pieces

_lock = threading.Lock()
_rec = None


def available() -> bool:
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        return False
    return (MODEL_DIR / "tokens.txt").is_file()


def _recognizer():
    global _rec
    if _rec is None:
        if not available():
            raise RuntimeError("speech model not installed: models/asr/moonshine-tiny is missing")
        import sherpa_onnx
        m = MODEL_DIR
        _rec = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(m / "preprocess.onnx"), encoder=str(m / "encode.int8.onnx"),
            uncached_decoder=str(m / "uncached_decode.int8.onnx"),
            cached_decoder=str(m / "cached_decode.int8.onnx"),
            tokens=str(m / "tokens.txt"), num_threads=2)
    return _rec


def _split(samples: np.ndarray, sr: int) -> list[np.ndarray]:
    """Cut at the quietest 100 ms near each CHUNK_SECONDS boundary, so words aren't split."""
    out, start, n, win = [], 0, samples.size, sr // 10
    while n - start > CHUNK_SECONDS * sr:
        lo, hi = start + (CHUNK_SECONDS - 5) * sr, start + CHUNK_SECONDS * sr
        frames = samples[lo:hi][: (hi - lo) // win * win].reshape(-1, win)
        cut = lo + int(np.argmin((frames ** 2).mean(axis=1))) * win + win // 2
        out.append(samples[start:cut])
        start = cut
    out.append(samples[start:])
    return out


def transcribe(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
    """samples: mono float32 in [-1, 1]."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size > MAX_SECONDS * sample_rate:
        raise ValueError(f"recording is longer than {MAX_SECONDS} s")
    if samples.size < sample_rate // 5 or float(np.abs(samples).max(initial=0)) < 1e-3:
        return ""                                               # too short, or silence
    texts = []
    with _lock:
        rec = _recognizer()
        for piece in _split(samples, sample_rate):
            s = rec.create_stream()
            s.accept_waveform(sample_rate, piece)
            rec.decode_stream(s)
            texts.append(s.result.text.strip())
    return " ".join(t for t in texts if t)


def transcribe_pcm16(data: bytes, sample_rate: int = SAMPLE_RATE) -> str:
    """Little-endian 16-bit mono PCM, as the web UI sends it."""
    if len(data) % 2:
        raise ValueError("PCM data has an odd number of bytes")
    pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    return transcribe(pcm, sample_rate)
