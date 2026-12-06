"""
Microphone capture and Whisper Speech-to-Text (STT) module for Cozmo-MCP.
Supports:
  - Microphone recording on macOS/Linux/Windows via `sounddevice`, `ffmpeg`
    (AVFoundation on macOS), or `sox` (`rec`).
  - Whisper transcription via `faster-whisper`, `openai-whisper`, `whisper-cli`
    (whisper.cpp), or OpenAI Whisper REST API (`OPENAI_API_KEY`).
"""

import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from typing import Any, Callable, Dict, List, Optional

DEFAULT_SAMPLE_RATE = 16000  # Whisper's native sample rate


def record_microphone_to_wav(
    wav_path: str,
    duration: float = 4.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    device: Optional[str] = None,
) -> str:
    """
    Record audio from the computer's microphone into a 16kHz mono PCM WAV file.
    Tries `sounddevice` -> `ffmpeg` -> `rec` (sox).
    """
    dur = max(0.5, float(duration))

    # 1. Try sounddevice (cleanest cross-platform Python mic capture)
    try:
        import sounddevice as sd
        import numpy as np

        frames = int(round(dur * sample_rate))
        audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16", device=device)
        sd.wait()
        pcm_bytes = np.asarray(audio, dtype=np.int16).tobytes()
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm_bytes)
        return "sounddevice"
    except ImportError:
        pass
    except Exception:
        # Fall through to CLI recorders if sounddevice fails to open device
        pass

    # 2. Try ffmpeg (AVFoundation on macOS, Pulse/ALSA on Linux, dshow on Windows)
    if shutil.which("ffmpeg"):
        if sys.platform == "darwin":
            input_fmt = "avfoundation"
            input_dev = device if device is not None else ":0"
        elif sys.platform == "win32":
            input_fmt = "dshow"
            input_dev = device if device is not None else "audio=Microphone"
        else:
            input_fmt = "pulse"
            input_dev = device if device is not None else "default"

        cmd = [
            "ffmpeg", "-y",
            "-f", input_fmt,
            "-i", input_dev,
            "-t", f"{dur:.2f}",
            "-ar", str(sample_rate),
            "-ac", "1",
            "-f", "wav",
            wav_path,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=dur + 10)
        if res.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
            return f"ffmpeg ({input_fmt})"

    # 3. Try SoX `rec`
    if shutil.which("rec"):
        cmd = [
            "rec", "-q",
            "-r", str(sample_rate),
            "-c", "1",
            "-b", "16",
            wav_path,
            "trim", "0", f"{dur:.2f}",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=dur + 10)
        if res.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
            return "sox (rec)"

    raise RuntimeError(
        "No microphone recording backend available. Install `sounddevice` (`pip install sounddevice`) "
        "or `ffmpeg` (`brew install ffmpeg` on macOS)."
    )


_FASTER_WHISPER_CACHE: Dict[tuple, Any] = {}


def _get_faster_whisper_model(model_name: str) -> Any:
    from faster_whisper import WhisperModel

    env_dev = os.environ.get("COZMO_WHISPER_DEVICE", "").strip().lower()
    if env_dev == "mps":
        candidates = [("mps", "float16"), ("mps", "default"), ("auto", "int8")]
    else:
        # Default to stable CPU/auto int8; experimental MPS can hang after several calls on macOS
        candidates = [("auto", "int8")]
    last_err: Optional[Exception] = None
    for dev, ctype in candidates:
        key = (model_name, dev, ctype)
        if key in _FASTER_WHISPER_CACHE:
            return _FASTER_WHISPER_CACHE[key]
        try:
            model = WhisperModel(model_name, device=dev, compute_type=ctype)
            _FASTER_WHISPER_CACHE[key] = model
            return model
        except Exception as exc:
            last_err = exc
            continue
    raise last_err  # type: ignore[misc]


def _transcribe_faster_whisper(wav_path: str, model_name: str, language: Optional[str]) -> Optional[str]:
    try:
        model = _get_faster_whisper_model(model_name)
    except ImportError:
        return None

    try:
        segments, _ = model.transcribe(
            wav_path,
            language=language or None,
            vad_filter=True,
            condition_on_previous_text=False,
        )
    except Exception:
        segments, _ = model.transcribe(
            wav_path,
            language=language or None,
            condition_on_previous_text=False,
        )
    return " ".join(seg.text.strip() for seg in segments).strip()


def _transcribe_openai_whisper(wav_path: str, model_name: str, language: Optional[str]) -> Optional[str]:
    try:
        import whisper
        model = whisper.load_model(model_name)
        kwargs: Dict[str, Any] = {}
        if language:
            kwargs["language"] = language
        result = model.transcribe(wav_path, **kwargs)
        return str(result.get("text", "")).strip()
    except ImportError:
        return None


def _transcribe_whisper_cli(wav_path: str, language: Optional[str]) -> Optional[str]:
    cli_bin = shutil.which("whisper-cli") or shutil.which("whisper")
    if not cli_bin:
        return None
    try:
        cmd = [cli_bin, wav_path]
        if os.path.basename(cli_bin) == "whisper-cli":
            model_path = os.environ.get("WHISPER_CPP_MODEL", "")
            if not model_path or not os.path.isfile(model_path):
                return None
            cmd = [cli_bin, "-m", model_path, "-f", wav_path, "-nt"]
            if language:
                cmd.extend(["-l", language])
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            if res.returncode == 0:
                return res.stdout.decode("utf-8", errors="replace").strip()
            return None

        # openai-whisper CLI fallback
        with tempfile.TemporaryDirectory() as tmp_dir:
            cmd = [cli_bin, wav_path, "--output_format", "txt", "--output_dir", tmp_dir]
            if language:
                cmd.extend(["--language", language])
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            if res.returncode == 0:
                base = os.path.splitext(os.path.basename(wav_path))[0] + ".txt"
                txt_path = os.path.join(tmp_dir, base)
                if os.path.isfile(txt_path):
                    with open(txt_path, "r", encoding="utf-8") as f:
                        return f.read().strip()
        return None
    except Exception:
        return None


def _transcribe_openai_api(wav_path: str, language: Optional[str]) -> Optional[str]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    import urllib.request

    boundary = f"----CozmoMCPBoundary{uuid.uuid4().hex}"
    body = io.BytesIO()

    def _add_field(name: str, value: str) -> None:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.write(value.encode("utf-8"))
        body.write(b"\r\n")

    _add_field("model", os.environ.get("OPENAI_WHISPER_MODEL", "whisper-1"))
    if language:
        _add_field("language", language)

    with open(wav_path, "rb") as f:
        wav_bytes = f.read()

    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(
        f'Content-Disposition: form-data; name="file"; filename="{os.path.basename(wav_path)}"\r\n'.encode("utf-8")
    )
    body.write(b"Content-Type: audio/wav\r\n\r\n")
    body.write(wav_bytes)
    body.write(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    req = urllib.request.Request(
        "https://api.openai.com/v1/audio/transcriptions",
        data=body.getvalue(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("text", "")).strip()


def transcribe_wav_with_whisper(
    wav_path: str,
    model_name: str = "base",
    language: Optional[str] = "en",
) -> Dict[str, str]:
    """
    Transcribe a WAV file using the best available Whisper backend.
    Order: faster-whisper -> openai-whisper -> whisper CLI -> OpenAI Whisper API.
    """
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"Audio file not found: '{wav_path}'")

    for backend_name, fn in (
        ("faster-whisper", lambda: _transcribe_faster_whisper(wav_path, model_name, language)),
        ("openai-whisper", lambda: _transcribe_openai_whisper(wav_path, model_name, language)),
        ("whisper-cli", lambda: _transcribe_whisper_cli(wav_path, language)),
        ("openai-api", lambda: _transcribe_openai_api(wav_path, language)),
    ):
        text = fn()
        if text is not None:
            return {"text": text, "backend": backend_name}

    raise RuntimeError(
        "No Whisper backend available. Install `faster-whisper` (`pip install faster-whisper`) "
        "or `openai-whisper`, or set `OPENAI_API_KEY`."
    )


def listen_and_transcribe(
    duration: float = 4.0,
    model_name: str = "base",
    language: Optional[str] = "en",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Record from the microphone and transcribe the spoken utterance with Whisper."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_wav = f.name

    try:
        mic_backend = record_microphone_to_wav(temp_wav, duration=duration, device=device)
        res = transcribe_wav_with_whisper(temp_wav, model_name=model_name, language=language)
        return {
            "text": res["text"],
            "whisper_backend": res["backend"],
            "mic_backend": mic_backend,
            "duration": float(duration),
        }
    finally:
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except OSError:
                pass


def _pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute RMS amplitude of 16-bit mono PCM audio using stdlib (Python 3.13+ safe)."""
    count = len(pcm_bytes) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", pcm_bytes[: count * 2])
    mean_sq = sum(s * s for s in samples) / count
    return math.sqrt(mean_sq)


def listen_for_utterance(
    model_name: str = "base",
    language: Optional[str] = "en",
    device: Optional[str] = None,
    energy_threshold: Optional[float] = None,
    silence_timeout: float = 0.9,
    max_duration: float = 8.0,
    min_speech_duration: float = 0.25,
    stop_event: Optional[threading.Event] = None,
    on_speech_start: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """
    Continuously monitor the microphone and capture one spoken utterance hands-free.

    With `sounddevice`: streams 100ms chunks, calibrates ambient noise if
    `energy_threshold` is None, starts recording when RMS exceeds threshold,
    and stops after `silence_timeout` seconds of silence.
    Without `sounddevice`: records short 3s chunks via ffmpeg/sox and skips
    silent chunks before running Whisper.
    """
    sample_rate = DEFAULT_SAMPLE_RATE
    recorded_chunks: List[bytes] = []
    mic_backend = "none"
    peak_rms = 0.0

    try:
        import sounddevice as sd
        import numpy as np

        chunk_samples = int(sample_rate * 0.1)  # 100ms chunks
        mic_backend = "sounddevice"
        ambient_samples: List[float] = []
        threshold = energy_threshold

        speech_started = False
        silence_elapsed = 0.0
        speech_elapsed = 0.0
        total_elapsed = 0.0

        with sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16", device=device) as stream:
            while not (stop_event and stop_event.is_set()):
                data, _ = stream.read(chunk_samples)
                pcm = np.asarray(data, dtype=np.int16).tobytes()
                rms = _pcm16_rms(pcm)
                peak_rms = max(peak_rms, rms)
                total_elapsed += 0.1

                if threshold is None:
                    ambient_samples.append(rms)
                    if len(ambient_samples) >= 5:  # 0.5s ambient calibration
                        avg_noise = sum(ambient_samples) / len(ambient_samples)
                        threshold = max(250.0, avg_noise * 2.2)
                    continue

                if not speech_started:
                    if rms >= threshold:
                        speech_started = True
                        if on_speech_start:
                            try:
                                on_speech_start()
                            except Exception:
                                pass
                        recorded_chunks.append(pcm)
                        speech_elapsed = 0.1
                        silence_elapsed = 0.0
                    elif total_elapsed >= max_duration:
                        return {
                            "text": "",
                            "whisper_backend": "skipped-silence",
                            "mic_backend": mic_backend,
                            "rms": round(peak_rms, 1),
                        }
                else:
                    recorded_chunks.append(pcm)
                    speech_elapsed += 0.1
                    if rms >= threshold * 0.75:
                        silence_elapsed = 0.0
                    else:
                        silence_elapsed += 0.1
                    if silence_elapsed >= silence_timeout or speech_elapsed >= max_duration:
                        break

        if not recorded_chunks or speech_elapsed < min_speech_duration:
            return {
                "text": "",
                "whisper_backend": "skipped-silence",
                "mic_backend": mic_backend,
                "rms": round(peak_rms, 1),
            }

        pcm_all = b"".join(recorded_chunks)
    except ImportError:
        # Fallback when sounddevice is unavailable: record 3s chunk and check RMS
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_chunk = f.name
        try:
            mic_backend = record_microphone_to_wav(tmp_chunk, duration=3.0, device=device)
            with wave.open(tmp_chunk, "rb") as w:
                pcm_all = w.readframes(w.getnframes())
            peak_rms = _pcm16_rms(pcm_all)
            thresh = energy_threshold if energy_threshold is not None else 250.0
            if peak_rms < thresh:
                return {
                    "text": "",
                    "whisper_backend": "skipped-silence",
                    "mic_backend": mic_backend,
                    "rms": round(peak_rms, 1),
                }
        finally:
            if os.path.exists(tmp_chunk):
                try:
                    os.remove(tmp_chunk)
                except OSError:
                    pass

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_wav = f.name
    try:
        with wave.open(temp_wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm_all)
        res = transcribe_wav_with_whisper(temp_wav, model_name=model_name, language=language)
        return {
            "text": res["text"],
            "whisper_backend": res["backend"],
            "mic_backend": mic_backend,
            "rms": round(peak_rms, 1),
        }
    finally:
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except OSError:
                pass
