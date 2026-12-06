"""
Voice and audio playback support for Cozmo robot.
Provides Text-to-Speech (TTS) synthesis with Cozmo-like robotic voice effects,
audio file format conversion (ensuring 22050Hz 16-bit mono PCM), and playback control.
"""

import os
import sys
import io
import wave
import struct
import shutil
import tempfile
import threading
import subprocess
from typing import Optional, Union, List
import pycozmo


# Audio output routing configuration: "cozmo" (default), "computer", or "both"
VALID_AUDIO_OUTPUTS = ("cozmo", "computer", "both")
_AUDIO_OUTPUT_ALIASES = {
    "cozmo": "cozmo",
    "robot": "cozmo",
    "hardware": "cozmo",
    "computer": "computer",
    "local": "computer",
    "speaker": "computer",
    "speakers": "computer",
    "pc": "computer",
    "mac": "computer",
    "host": "computer",
    "system": "computer",
    "both": "both",
    "all": "both",
}
_TRUTHY_VALUES = {"1", "true", "yes", "on"}

_audio_output_override: Optional[str] = None
_computer_volume: int = 100  # 0 to 100
_voice_clone_ref_override: Optional[str] = None


def get_voice_clone_reference() -> Optional[str]:
    """Return configured reference WAV path for voice-cloned TTS, or None."""
    if _voice_clone_ref_override is not None:
        return _voice_clone_ref_override or None
    env_ref = os.environ.get("COZMO_VOICE_CLONE_REF", "").strip()
    return env_ref or None


def set_voice_clone_reference(wav_path: Optional[str]) -> Optional[str]:
    """Set (or clear with None) a reference WAV file for voice-cloned TTS."""
    global _voice_clone_ref_override
    if not wav_path:
        _voice_clone_ref_override = ""
        return None
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"Voice clone reference file not found: '{wav_path}'")
    _voice_clone_ref_override = wav_path
    return wav_path


def normalize_audio_output(output: str) -> str:
    """Validate and normalize an audio output target to 'cozmo', 'computer', or 'both'."""
    if not output or not isinstance(output, str):
        raise ValueError("Audio output must be one of: 'cozmo', 'computer', 'both'.")
    key = output.strip().lower()
    canonical = _AUDIO_OUTPUT_ALIASES.get(key)
    if not canonical:
        raise ValueError(
            f"Unknown audio output '{output}'. Valid options are: 'cozmo', 'computer', 'both'."
        )
    return canonical


def get_audio_output() -> str:
    """
    Get the active audio output target ('cozmo', 'computer', or 'both').
    Precedence:
      1. Explicit runtime/CLI override via set_audio_output()
      2. COZMO_AUDIO_OUTPUT environment variable
      3. COZMO_USE_COMPUTER_SPEAKER truthy environment variable -> 'computer'
      4. Default: 'cozmo'
    """
    if _audio_output_override is not None:
        return _audio_output_override

    env_output = os.environ.get("COZMO_AUDIO_OUTPUT", "").strip()
    if env_output:
        return normalize_audio_output(env_output)

    env_flag = os.environ.get("COZMO_USE_COMPUTER_SPEAKER", "").strip().lower()
    if env_flag in _TRUTHY_VALUES:
        return "computer"

    return "cozmo"


def set_audio_output(output: Optional[str]) -> str:
    """
    Set the runtime audio output target ('cozmo', 'computer', 'both').
    Pass None to clear the override and fall back to environment variables / default.
    """
    global _audio_output_override
    if output is None:
        _audio_output_override = None
        return get_audio_output()
    canonical = normalize_audio_output(output)
    _audio_output_override = canonical
    return canonical


def get_computer_volume() -> int:
    """Return current software volume (0-100) used for computer speaker playback."""
    return _computer_volume


def set_computer_volume(volume: int) -> int:
    """Set software volume (0-100) used for computer speaker playback."""
    global _computer_volume
    _computer_volume = max(0, min(100, int(volume)))
    return _computer_volume


def _get_wav_duration(wav_path: str) -> float:
    """Return duration of a WAV file in seconds (0.0 if unreadable)."""
    try:
        with wave.open(wav_path, "rb") as w:
            rate = w.getframerate()
            return w.getnframes() / float(rate) if rate > 0 else 0.0
    except Exception:
        return 0.0


def _scale_wav_volume(input_wav_data: bytes, volume: int) -> bytes:
    """
    Scale PCM amplitude of a WAV byte stream by volume (0-100).
    Returns input unchanged when volume >= 100.
    """
    clamped = max(0, min(100, int(volume)))
    if clamped >= 100:
        return input_wav_data

    gain = clamped / 100.0
    with wave.open(io.BytesIO(input_wav_data), "rb") as r:
        nchannels = r.getnchannels()
        sampwidth = r.getsampwidth()
        framerate = r.getframerate()
        nframes = r.getnframes()
        raw_frames = r.readframes(nframes)

    if sampwidth == 2:
        count = nframes * nchannels
        samples = struct.unpack(f"<{count}h", raw_frames)
        scaled = [max(-32768, min(32767, int(round(s * gain)))) for s in samples]
        out_frames = struct.pack(f"<{count}h", *scaled)
    elif sampwidth == 1:
        scaled = [max(0, min(255, int(round(128 + (b - 128) * gain)))) for b in raw_frames]
        out_frames = bytes(scaled)
    else:
        # Convert non-8/16-bit formats to 16-bit PCM then scale
        pcm16_wav = convert_audio_to_cozmo_wav(input_wav_data, pitch_factor=1.0, target_rate=framerate)
        return _scale_wav_volume(pcm16_wav, clamped)

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(out_frames)
    return out_buf.getvalue()


def _detect_computer_audio_player(wav_path: str) -> Optional[List[str]]:
    """
    Build the OS-native command to play a WAV file through the computer speaker.
    Returns None if no CLI player is found (Windows uses winsound directly).
    """
    if sys.platform == "darwin":
        if shutil.which("afplay"):
            return ["afplay", wav_path]
    elif sys.platform == "win32":
        return None

    # Linux / BSD / fallback players
    for cmd_name, args_fn in (
        ("paplay", lambda p: ["paplay", p]),
        ("pw-play", lambda p: ["pw-play", p]),
        ("aplay", lambda p: ["aplay", "-q", p]),
        ("ffplay", lambda p: ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", p]),
        ("play", lambda p: ["play", "-q", p]),
    ):
        if shutil.which(cmd_name):
            return args_fn(wav_path)

    return None


def _run_computer_playback(play_path: str, cleanup: bool) -> None:
    """Execute blocking playback on the computer speaker and clean up temp file if owned."""
    try:
        if sys.platform == "win32":
            try:
                import winsound
                winsound.PlaySound(play_path, winsound.SND_FILENAME)
                return
            except Exception:
                if shutil.which("powershell"):
                    safe_path = os.path.abspath(play_path).replace("'", "''")
                    ps = f"(New-Object Media.SoundPlayer '{safe_path}').PlaySync()"
                    subprocess.run(
                        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        check=True,
                    )
                    return
                raise RuntimeError("No Windows audio playback backend available.")

        cmd = _detect_computer_audio_player(play_path)
        if not cmd:
            raise RuntimeError(
                "No computer audio playback tool found. On macOS 'afplay' is used; "
                "on Linux install 'pulseaudio-utils' (paplay), 'pipewire' (pw-play), "
                "'alsa-utils' (aplay), or 'ffmpeg' (ffplay)."
            )
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode != 0:
            err_text = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Audio player '{cmd[0]}' failed (exit {result.returncode}): {err_text}")
    finally:
        if cleanup and os.path.exists(play_path):
            try:
                os.remove(play_path)
            except OSError:
                pass


def play_audio_on_computer(
    wav_path: str,
    wait: bool = True,
    volume: Optional[int] = None
) -> str:
    """
    Play a WAV audio file through the host computer's speakers.
    Safe with wait=False even if the caller immediately deletes `wav_path`.

    :param wav_path: Path to .wav file
    :param wait: If True, blocks until playback finishes
    :param volume: Optional software volume (0-100); defaults to current computer volume
    :return: Status message
    """
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    effective_vol = get_computer_volume() if volume is None else max(0, min(100, int(volume)))
    duration_sec = _get_wav_duration(wav_path)

    if effective_vol == 0:
        return f"Muted computer speaker playback (volume=0%, ~{duration_sec:.1f}s)"

    # Verify a player is available before spawning any background thread
    if sys.platform != "win32" and _detect_computer_audio_player(wav_path) is None:
        raise RuntimeError(
            "No computer audio playback tool found. On macOS 'afplay' is used; "
            "on Linux install 'pulseaudio-utils' (paplay), 'pipewire' (pw-play), "
            "'alsa-utils' (aplay), or 'ffmpeg' (ffplay)."
        )

    # Create a private temp copy when scaling volume or playing asynchronously so
    # callers can safely remove their own temp WAV immediately when wait=False.
    needs_temp_copy = (effective_vol < 100) or (not wait)
    if needs_temp_copy:
        with open(wav_path, "rb") as f:
            wav_bytes = f.read()
        if effective_vol < 100:
            wav_bytes = _scale_wav_volume(wav_bytes, effective_vol)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_f:
            tmp_f.write(wav_bytes)
            play_path = tmp_f.name
        cleanup_copy = True
    else:
        play_path = wav_path
        cleanup_copy = False

    if wait:
        _run_computer_playback(play_path, cleanup=cleanup_copy)
    else:
        t = threading.Thread(
            target=_run_computer_playback,
            args=(play_path, cleanup_copy),
            daemon=True,
        )
        t.start()

    return f"Played audio on computer speaker (volume={effective_vol}%, ~{duration_sec:.1f}s)"


def is_valid_cozmo_wav(wav_path: str) -> bool:
    """
    Check if a WAV file is already in Cozmo's required format:
    16-bit PCM, 22050 Hz (or 48000 Hz), mono (1 channel).
    """
    try:
        with wave.open(wav_path, "rb") as w:
            return (
                w.getsampwidth() == 2
                and w.getframerate() in (22050, 48000)
                and w.getnchannels() == 1
            )
    except Exception:
        return False


def convert_audio_to_cozmo_wav(
    input_wav_data: bytes,
    pitch_factor: float = 1.0,
    target_rate: int = 22050
) -> bytes:
    """
    Convert WAV audio bytes into Cozmo's compatible format:
    22050 Hz, 16-bit signed PCM, Mono.
    Optionally applies pitch shifting via sample resampling (useful for Cozmo robot voice).
    """
    with wave.open(io.BytesIO(input_wav_data), "rb") as r:
        nchannels = r.getnchannels()
        sampwidth = r.getsampwidth()
        in_rate = r.getframerate()
        nframes = r.getnframes()
        raw_frames = r.readframes(nframes)

    # Decode raw PCM frames into integer samples
    if sampwidth == 2:
        fmt = f"<{nframes * nchannels}h"
        raw_samples = list(struct.unpack(fmt, raw_frames))
    elif sampwidth == 1:
        # 8-bit unsigned PCM to signed 16-bit range
        raw_samples = [((b - 128) << 8) for b in raw_frames]
    elif sampwidth == 3:
        # 24-bit PCM to 16-bit
        raw_samples = []
        for i in range(0, len(raw_frames), 3):
            val = int.from_bytes(raw_frames[i : i + 3], byteorder="little", signed=True)
            raw_samples.append(val >> 8)
    elif sampwidth == 4:
        # 32-bit PCM to 16-bit
        fmt = f"<{nframes * nchannels}i"
        raw_samples = [s >> 16 for s in struct.unpack(fmt, raw_frames)]
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    if not raw_samples:
        # Return empty 22050Hz mono WAV
        out_buf = io.BytesIO()
        with wave.open(out_buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(target_rate)
        return out_buf.getvalue()

    # Downmix to mono if multi-channel
    if nchannels > 1:
        mono_samples = [
            sum(raw_samples[i : i + nchannels]) / nchannels
            for i in range(0, len(raw_samples), nchannels)
        ]
    else:
        mono_samples = [float(s) for s in raw_samples]

    # Calculate resampling step combining rate conversion and pitch factor
    resample_step = (in_rate / float(target_rate)) * max(0.2, min(3.0, pitch_factor))
    out_len = int(len(mono_samples) / resample_step)

    out_samples = []
    for i in range(out_len):
        pos = i * resample_step
        idx = int(pos)
        frac = pos - idx
        if idx + 1 < len(mono_samples):
            val = (1.0 - frac) * mono_samples[idx] + frac * mono_samples[idx + 1]
        elif idx < len(mono_samples):
            val = mono_samples[idx]
        else:
            val = 0.0
        # Clip to 16-bit signed integer range
        val_int = max(-32768, min(32767, int(round(val))))
        out_samples.append(val_int)

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(target_rate)
        w.writeframes(struct.pack(f"<{len(out_samples)}h", *out_samples))
    return out_buf.getvalue()


def _tts_macos_say(text: str, temp_wav_path: str, speed: float = 1.0) -> bool:
    """Synthesize text using macOS built-in 'say' command."""
    if sys.platform != "darwin" or not shutil.which("say"):
        return False
    try:
        # Standard speech rate on macOS is ~175-190 wpm
        rate = int(185 * max(0.5, min(2.5, speed)))
        # Generate 22050Hz 16-bit LE mono directly
        cmd = ["say", "-r", str(rate), "-o", temp_wav_path, "--data-format=LEI16@22050", text]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        return result.returncode == 0 and os.path.exists(temp_wav_path) and os.path.getsize(temp_wav_path) > 44
    except Exception:
        return False


def _tts_espeak(text: str, temp_wav_path: str, speed: float = 1.0) -> bool:
    """Synthesize text using espeak-ng or espeak CLI."""
    cmd_name = shutil.which("espeak-ng") or shutil.which("espeak")
    if not cmd_name:
        return False
    try:
        speed_wpm = int(160 * max(0.5, min(2.5, speed)))
        cmd = [cmd_name, "-s", str(speed_wpm), "-w", temp_wav_path, text]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        return result.returncode == 0 and os.path.exists(temp_wav_path) and os.path.getsize(temp_wav_path) > 44
    except Exception:
        return False


def _tts_windows_powershell(text: str, temp_wav_path: str) -> bool:
    """Synthesize text using Windows PowerShell System.Speech."""
    if sys.platform != "win32" or not shutil.which("powershell"):
        return False
    try:
        # Sanitize single quotes in text
        safe_text = text.replace("'", "''")
        win_path = os.path.abspath(temp_wav_path).replace("'", "''")
        ps_script = (
            f"Add-Type -AssemblyName System.Speech; "
            f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{win_path}'); "
            f"$s.Speak('{safe_text}'); "
            f"$s.Dispose()"
        )
        cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        return result.returncode == 0 and os.path.exists(temp_wav_path) and os.path.getsize(temp_wav_path) > 44
    except Exception:
        return False


def _tts_xtts_clone(text: str, temp_wav_path: str, speaker_wav: str, language: str = "en") -> bool:
    """Synthesize voice-cloned speech using Coqui XTTS-v2 (if `TTS` package is installed)."""
    if not speaker_wav or not os.path.isfile(speaker_wav):
        return False
    try:
        from TTS.api import TTS
        model_name = os.environ.get("COZMO_XTTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")
        tts = TTS(model_name)
        tts.tts_to_file(text=text, speaker_wav=speaker_wav, language=language, file_path=temp_wav_path)
        return os.path.exists(temp_wav_path) and os.path.getsize(temp_wav_path) > 44
    except Exception:
        return False


def _tts_elevenlabs(text: str, temp_wav_path: str) -> bool:
    """
    Synthesize voice-cloned speech using ElevenLabs API (if ELEVENLABS_API_KEY &
    ELEVENLABS_VOICE_ID are set). Uses ffmpeg (if available) to convert MP3 to WAV.
    """
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "").strip()
    if not api_key or not voice_id or not shutil.which("ffmpeg"):
        return False
    try:
        import json
        import urllib.request

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        payload = json.dumps({
            "text": text,
            "model_id": os.environ.get("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"),
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            mp3_bytes = resp.read()

        mp3_path = temp_wav_path + ".mp3"
        with open(mp3_path, "wb") as f:
            f.write(mp3_bytes)
        try:
            res = subprocess.run(
                ["ffmpeg", "-y", "-i", mp3_path, "-ar", "22050", "-ac", "1", "-f", "wav", temp_wav_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15,
            )
            return res.returncode == 0 and os.path.exists(temp_wav_path) and os.path.getsize(temp_wav_path) > 44
        finally:
            if os.path.exists(mp3_path):
                try:
                    os.remove(mp3_path)
                except OSError:
                    pass
    except Exception:
        return False


def _tts_pyttsx3(text: str, temp_wav_path: str, speed: float = 1.0) -> bool:
    """Synthesize text using pyttsx3 library."""
    try:
        import pyttsx3
        engine = pyttsx3.init()
        current_rate = engine.getProperty("rate") or 200
        engine.setProperty("rate", int(current_rate * max(0.5, min(2.5, speed))))
        engine.save_to_file(text, temp_wav_path)
        engine.runAndWait()
        return os.path.exists(temp_wav_path) and os.path.getsize(temp_wav_path) > 44
    except Exception:
        return False


def synthesize_speech_to_cozmo_wav(
    text: str,
    cozmo_voice: bool = True,
    speed: float = 1.0,
    pitch: float = 1.0,
    voice_clone_ref: Optional[str] = None
) -> bytes:
    """
    Synthesize speech for given text and return Cozmo-compatible WAV bytes
    (22050 Hz, 16-bit mono PCM).
    Supports optional voice-cloned TTS (Coqui XTTS-v2 via reference WAV or ElevenLabs API)
    with automatic fallback to local OS TTS + Cozmo robotic pitch shifting.
    
    :param text: Text to speak
    :param cozmo_voice: If True, applies Cozmo's signature high-pitched robotic voice
    :param speed: Speech rate multiplier (0.5 to 2.0)
    :param pitch: Pitch multiplier (0.5 to 2.0)
    :param voice_clone_ref: Optional reference WAV path for zero-shot voice cloning
    :return: WAV bytes ready for Cozmo
    """
    if not text or not text.strip():
        raise ValueError("Text to speak cannot be empty.")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_wav_path = f.name

    try:
        success = False
        used_cloned_voice = False
        clone_ref = voice_clone_ref or get_voice_clone_reference()

        # 1. Try voice-cloned TTS first if configured
        if clone_ref:
            success = _tts_xtts_clone(text, temp_wav_path, speaker_wav=clone_ref)
            used_cloned_voice = success
        if not success and os.environ.get("ELEVENLABS_API_KEY") and os.environ.get("ELEVENLABS_VOICE_ID"):
            success = _tts_elevenlabs(text, temp_wav_path)
            used_cloned_voice = success

        # 2. Fallback to available local TTS backends in priority order
        if not success and sys.platform == "darwin":
            success = _tts_macos_say(text, temp_wav_path, speed=speed)
        elif not success and sys.platform == "win32":
            success = _tts_windows_powershell(text, temp_wav_path)

        if not success:
            success = _tts_espeak(text, temp_wav_path, speed=speed)

        if not success:
            success = _tts_pyttsx3(text, temp_wav_path, speed=speed)

        if not success:
            raise RuntimeError(
                "No Text-to-Speech engine available. Please install 'pyttsx3' (`pip install pyttsx3`), "
                "or on Linux install espeak (`sudo apt-get install espeak-ng`), or run on macOS/Windows."
            )

        with open(temp_wav_path, "rb") as f_wav:
            raw_wav_bytes = f_wav.read()

        # Preserve cloned voice timbre if XTTS/ElevenLabs succeeded; otherwise apply Cozmo pitch shift
        pitch_multiplier = 1.0 if used_cloned_voice else (1.35 if cozmo_voice else 1.0)
        final_pitch = pitch_multiplier * pitch

        cozmo_wav_bytes = convert_audio_to_cozmo_wav(
            raw_wav_bytes,
            pitch_factor=final_pitch,
            target_rate=22050
        )
        return cozmo_wav_bytes

    finally:
        if os.path.exists(temp_wav_path):
            try:
                os.remove(temp_wav_path)
            except OSError:
                pass


def play_audio_on_cozmo(
    cli: pycozmo.Client,
    wav_path: str,
    wait: bool = True
) -> str:
    """
    Play a WAV file on Cozmo's speaker.
    Converts to 22050Hz 16-bit mono if the input file format differs.
    
    :param cli: Connected PyCozmo client instance
    :param wav_path: Path to .wav file
    :param wait: If True, blocks until audio playback finishes
    :return: Status message
    """
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    # Check if format conversion is needed
    if is_valid_cozmo_wav(wav_path):
        target_path = wav_path
        cleanup_temp = False
    else:
        with open(wav_path, "rb") as f:
            raw_data = f.read()
        converted_data = convert_audio_to_cozmo_wav(raw_data, pitch_factor=1.0)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_f:
            tmp_f.write(converted_data)
            target_path = tmp_f.name
        cleanup_temp = True

    try:
        pkts = pycozmo.audio.load_wav(target_path)
        if not pkts:
            return "Audio file contained no playable frames."

        # Audio frame duration in seconds (~33.74 ms per 744 samples at 22050Hz)
        duration_sec = len(pkts) * (744.0 / 22050.0)

        # Queue audio packets to Cozmo animation controller
        cli.anim_controller.play_audio(pkts)

        if wait:
            # Wait for audio to complete with buffer timeout
            timeout = max(duration_sec + 2.0, 3.0)
            try:
                cli.wait_for(pycozmo.event.EvtAudioCompleted, timeout=timeout)
            except Exception:
                # If event timeout occurs, audio queue has likely finished anyway
                pass

        return f"Played audio successfully ({len(pkts)} frames, ~{duration_sec:.1f}s)"

    finally:
        if cleanup_temp and os.path.exists(target_path):
            try:
                os.remove(target_path)
            except OSError:
                pass


def play_audio(
    cli: Optional[pycozmo.Client],
    wav_path: str,
    wait: bool = True,
    output: Optional[str] = None
) -> str:
    """
    Play a WAV file routed according to the configured audio output target:
      - 'cozmo': Play on Cozmo's onboard speaker (requires connected `cli`)
      - 'computer': Play on the host computer's speaker
      - 'both': Play on both Cozmo and the host computer's speaker
    """
    target = normalize_audio_output(output) if output is not None else get_audio_output()

    if target == "computer":
        return play_audio_on_computer(wav_path, wait=wait)

    if target == "cozmo":
        if cli is None:
            raise RuntimeError("Not connected to Cozmo. Call connect_to_cozmo first.")
        return play_audio_on_cozmo(cli, wav_path, wait=wait)

    # target == "both"
    if cli is None:
        raise RuntimeError("Not connected to Cozmo. Call connect_to_cozmo first.")

    # Queue Cozmo audio first (non-blocking) so both speakers play roughly in sync
    cozmo_res = play_audio_on_cozmo(cli, wav_path, wait=False)
    comp_res = play_audio_on_computer(wav_path, wait=wait)
    return f"{cozmo_res}; {comp_res}"
