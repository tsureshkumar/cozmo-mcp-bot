"""
Unit tests for Cozmo voice capability and server integration.
"""

import os
import io
import wave
import struct
import math
import tempfile
import asyncio
import pytest
import pycozmo

from cozmo_mcp.robot import voice
from cozmo_mcp import cozmo, server


def create_pcm_wav(
    channels: int = 1,
    sampwidth: int = 2,
    framerate: int = 44100,
    duration: float = 0.2,
    freq: float = 440.0
) -> bytes:
    """Helper to generate in-memory WAV files with arbitrary audio formats."""
    num_frames = int(framerate * duration)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)

        samples = []
        for i in range(num_frames):
            sin_val = math.sin(2 * math.pi * freq * i / framerate)
            if sampwidth == 1:
                # 8-bit unsigned (0-255)
                val = int(128 + 100 * sin_val)
                frame = bytes([val] * channels)
            elif sampwidth == 2:
                # 16-bit signed
                val = int(25000 * sin_val)
                frame = struct.pack(f"<{channels}h", *([val] * channels))
            elif sampwidth == 3:
                # 24-bit signed
                val = int(6000000 * sin_val)
                val_bytes = val.to_bytes(3, byteorder="little", signed=True)
                frame = val_bytes * channels
            elif sampwidth == 4:
                # 32-bit signed
                val = int(1000000000 * sin_val)
                frame = struct.pack(f"<{channels}i", *([val] * channels))
            else:
                raise ValueError(f"Unsupported sampwidth: {sampwidth}")
            samples.append(frame)

        w.writeframes(b"".join(samples))
    return out.getvalue()


def test_is_valid_cozmo_wav():
    valid_wav = create_pcm_wav(channels=1, sampwidth=2, framerate=22050, duration=0.1)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(valid_wav)
        valid_path = f.name

    invalid_wav = create_pcm_wav(channels=2, sampwidth=2, framerate=44100, duration=0.1)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(invalid_wav)
        invalid_path = f.name

    try:
        assert voice.is_valid_cozmo_wav(valid_path) is True
        assert voice.is_valid_cozmo_wav(invalid_path) is False
    finally:
        os.remove(valid_path)
        os.remove(invalid_path)


def test_convert_audio_formats():
    """Verify various sample rates, channels, and bit depths convert to Cozmo's 22050Hz 16-bit mono."""
    test_cases = [
        # (channels, sampwidth, framerate)
        (1, 2, 16000),
        (2, 2, 44100),
        (2, 2, 48000),
        (1, 1, 22050),
        (1, 3, 44100),
        (2, 4, 32000),
    ]

    for ch, sw, fr in test_cases:
        src_bytes = create_pcm_wav(channels=ch, sampwidth=sw, framerate=fr, duration=0.15)
        converted = voice.convert_audio_to_cozmo_wav(src_bytes, pitch_factor=1.2, target_rate=22050)
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(converted)
            tmp_path = tmp.name

        try:
            assert voice.is_valid_cozmo_wav(tmp_path) is True
            # Verify PyCozmo audio loader parses the converted wav without error
            pkts = pycozmo.audio.load_wav(tmp_path)
            assert len(pkts) > 0
            assert isinstance(pkts[0], pycozmo.protocol_encoder.OutputAudio)
        finally:
            os.remove(tmp_path)


def test_tts_synthesis():
    """Verify TTS synthesis generates valid Cozmo audio packets."""
    wav_bytes = voice.synthesize_speech_to_cozmo_wav(
        text="Hello Cozmo robot",
        cozmo_voice=True,
        speed=1.1,
        pitch=1.2
    )
    assert len(wav_bytes) > 500

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
        path = f.name

    try:
        assert voice.is_valid_cozmo_wav(path) is True
        pkts = pycozmo.audio.load_wav(path)
        assert len(pkts) > 0
    finally:
        os.remove(path)


def test_tts_empty_text():
    """Empty or whitespace text should raise ValueError."""
    with pytest.raises(ValueError):
        voice.synthesize_speech_to_cozmo_wav("")
    with pytest.raises(ValueError):
        voice.synthesize_speech_to_cozmo_wav("   ")


@pytest.mark.asyncio
async def test_server_tools_when_disconnected():
    """Verify server voice tools return clear error messages when robot is disconnected."""
    assert cozmo.cozmo_client is None

    res_say = await cozmo.say_text(text="Hello")
    assert "Not connected to Cozmo" in res_say

    res_speak = await cozmo.speak(text="Hello")
    assert "Not connected to Cozmo" in res_speak

    res_audio = await cozmo.play_audio(file_path="nonexistent.wav")
    assert "Not connected to Cozmo" in res_audio

    res_vol = await cozmo.set_volume(volume=50)
    assert "Not connected to Cozmo" in res_vol


@pytest.mark.asyncio
async def test_server_sequence_handling_when_disconnected():
    """Verify execute_movement_sequence handles voice commands properly."""
    commands = [
        {"action": "say_text", "text": "Hello world"},
        {"action": "play_audio", "file_path": "test.wav"},
        {"action": "set_volume", "volume": 80},
    ]
    res = await cozmo.execute_movement_sequence(commands)
    assert "Not connected to Cozmo" in res


@pytest.mark.asyncio
async def test_server_voice_tools_connected():
    """Verify server voice tools succeed when connected to Cozmo client."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_client.anim_controller = MagicMock()
    mock_client.wait_for = MagicMock()
    cozmo.cozmo_client = mock_client

    try:
        # Test say_text
        res_say = await cozmo.say_text("Hello Cozmo", cozmo_voice=True, wait=False)
        assert "Cozmo spoke" in res_say
        assert mock_client.anim_controller.play_audio.called

        # Test speak
        mock_client.anim_controller.play_audio.reset_mock()
        res_speak = await cozmo.speak("Testing speak alias", wait=False)
        assert "Cozmo spoke" in res_speak
        assert mock_client.anim_controller.play_audio.called

        # Test set_volume
        res_vol = await cozmo.set_volume(75)
        assert "75%" in res_vol
        mock_client.set_volume.assert_called_with(int(round(75 * 65535 / 100)))

        # Test sequence with voice actions
        commands = [
            {"action": "set_volume", "volume": 80},
            {"action": "say_text", "text": "Sequence speech test", "wait": False},
            {"action": "wait", "duration": 0.01},
        ]
        res_seq = await cozmo.execute_movement_sequence(commands)
        assert "Sequence speech test" in res_seq
    finally:
        cozmo.cozmo_client = None


def test_audio_output_config_precedence(monkeypatch):
    """Verify env vars, aliases, and runtime overrides for audio output routing."""
    monkeypatch.delenv("COZMO_AUDIO_OUTPUT", raising=False)
    monkeypatch.delenv("COZMO_USE_COMPUTER_SPEAKER", raising=False)
    voice.set_audio_output(None)

    try:
        # Default is cozmo
        assert voice.get_audio_output() == "cozmo"

        # Boolean env flag enables computer speaker
        monkeypatch.setenv("COZMO_USE_COMPUTER_SPEAKER", "true")
        assert voice.get_audio_output() == "computer"

        # COZMO_AUDIO_OUTPUT takes precedence over COZMO_USE_COMPUTER_SPEAKER
        monkeypatch.setenv("COZMO_AUDIO_OUTPUT", "cozmo")
        assert voice.get_audio_output() == "cozmo"

        monkeypatch.setenv("COZMO_AUDIO_OUTPUT", "local")
        assert voice.get_audio_output() == "computer"

        monkeypatch.setenv("COZMO_AUDIO_OUTPUT", "both")
        assert voice.get_audio_output() == "both"

        # Runtime override takes highest precedence
        assert voice.set_audio_output("speaker") == "computer"
        assert voice.get_audio_output() == "computer"

        # Invalid option raises ValueError
        with pytest.raises(ValueError, match="Unknown audio output"):
            voice.set_audio_output("bluetooth_toaster")
    finally:
        voice.set_audio_output(None)


def test_server_configure_from_args(monkeypatch):
    """Verify CLI flags passed via MCP server args configure audio routing."""
    monkeypatch.delenv("COZMO_AUDIO_OUTPUT", raising=False)
    monkeypatch.delenv("COZMO_USE_COMPUTER_SPEAKER", raising=False)
    voice.set_audio_output(None)

    try:
        server.configure_from_args(["--use-computer-speaker"])
        assert voice.get_audio_output() == "computer"

        server.configure_from_args(["--unknown-flag", "123", "--audio-output", "both"])
        assert voice.get_audio_output() == "both"

        server.configure_from_args(["--audio-output", "cozmo"])
        assert voice.get_audio_output() == "cozmo"
    finally:
        voice.set_audio_output(None)


def test_scale_wav_volume():
    """Verify software volume scaling halves amplitude at 50% and silences at 0%."""
    src_wav = create_pcm_wav(channels=1, sampwidth=2, framerate=22050, duration=0.05)

    assert voice._scale_wav_volume(src_wav, 100) == src_wav

    half_wav = voice._scale_wav_volume(src_wav, 50)
    with wave.open(io.BytesIO(src_wav), "rb") as r_src, wave.open(io.BytesIO(half_wav), "rb") as r_half:
        src_samples = struct.unpack(f"<{r_src.getnframes()}h", r_src.readframes(r_src.getnframes()))
        half_samples = struct.unpack(f"<{r_half.getnframes()}h", r_half.readframes(r_half.getnframes()))
    assert max(abs(s) for s in half_samples) <= max(abs(s) for s in src_samples) // 2 + 2

    muted_wav = voice._scale_wav_volume(src_wav, 0)
    with wave.open(io.BytesIO(muted_wav), "rb") as r_mute:
        mute_samples = struct.unpack(f"<{r_mute.getnframes()}h", r_mute.readframes(r_mute.getnframes()))
    assert all(s == 0 for s in mute_samples)


def test_play_audio_on_computer_wait_and_async(monkeypatch):
    """Verify computer playback invokes OS player cleanly for wait=True, wait=False, and mute."""
    import time
    from unittest.mock import MagicMock

    wav_bytes = create_pcm_wav(channels=1, sampwidth=2, framerate=22050, duration=0.1)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
        wav_path = f.name

    played_paths = []
    played_exists = []

    def fake_run(cmd, stdout=None, stderr=None):
        path = cmd[-1]
        played_paths.append(path)
        played_exists.append(os.path.exists(path))
        res = MagicMock()
        res.returncode = 0
        res.stderr = b""
        return res

    monkeypatch.setattr(voice.sys, "platform", "darwin")
    monkeypatch.setattr(voice, "_detect_computer_audio_player", lambda p: ["afplay", p])
    monkeypatch.setattr(voice.subprocess, "run", fake_run)
    voice.set_computer_volume(100)

    try:
        # Synchronous playback
        msg = voice.play_audio_on_computer(wav_path, wait=True)
        assert "computer speaker" in msg
        assert len(played_paths) == 1
        assert played_exists[0] is True

        # Muted playback skips spawning audio player
        msg_mute = voice.play_audio_on_computer(wav_path, wait=True, volume=0)
        assert "Muted" in msg_mute
        assert len(played_paths) == 1

        # Async playback (wait=False) makes a private copy safe from caller deleting wav_path
        msg_async = voice.play_audio_on_computer(wav_path, wait=False)
        assert "computer speaker" in msg_async
        os.remove(wav_path)  # Caller removes original immediately
        deadline = time.time() + 2.0
        while len(played_paths) < 2 and time.time() < deadline:
            time.sleep(0.01)
        assert len(played_paths) == 2
        assert played_exists[1] is True
        assert played_paths[1] != wav_path
        # Private copy should be cleaned up shortly after thread completes
        time.sleep(0.05)
        assert not os.path.exists(played_paths[1])
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
        voice.set_computer_volume(100)


@pytest.mark.asyncio
async def test_server_computer_speaker_routing(monkeypatch):
    """Verify say_text, play_audio, set_volume, and emote route to computer speaker when configured."""
    from unittest.mock import MagicMock

    computer_calls = []

    def fake_computer_play(wav_path, wait=True, volume=None):
        assert os.path.exists(wav_path)
        computer_calls.append((wav_path, wait))
        return "Played audio on computer speaker (volume=100%, ~0.2s)"

    monkeypatch.setattr(voice, "play_audio_on_computer", fake_computer_play)
    monkeypatch.setenv("COZMO_AUDIO_OUTPUT", "computer")
    voice.set_audio_output(None)
    voice.set_computer_volume(100)
    cozmo.cozmo_client = None

    wav_bytes = create_pcm_wav(channels=1, sampwidth=2, framerate=22050, duration=0.1)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
        wav_path = f.name

    try:
        # get_audio_output reflects env config
        status = await cozmo.get_audio_output()
        assert "'computer'" in status

        # say_text works via computer speaker even when Cozmo is disconnected
        res_say = await cozmo.say_text("Hello through computer", wait=True)
        assert "computer speaker" in res_say
        assert len(computer_calls) == 1

        # play_audio works via computer speaker
        res_play = await cozmo.play_audio(wav_path, wait=True)
        assert "computer speaker" in res_play
        assert len(computer_calls) == 2

        # set_volume adjusts computer volume without requiring Cozmo
        res_vol = await cozmo.set_volume(65)
        assert "Computer speaker volume set to 65%" in res_vol
        assert voice.get_computer_volume() == 65

        # When Cozmo IS connected, audio still routes to computer (NOT Cozmo speaker)
        mock_cli = MagicMock()
        mock_cli.anim_controller = MagicMock()
        mock_cli.anim_controller.queue = MagicMock()
        mock_cli.anim_controller.queue.lock = MagicMock()
        mock_cli.anim_controller.queue.image_queue = []
        cozmo.cozmo_client = mock_cli

        await cozmo.say_text("Still computer only", wait=True)
        assert not mock_cli.anim_controller.play_audio.called
        assert len(computer_calls) == 3

        # Emote vocalizations also route to computer speaker instead of Cozmo
        await cozmo.emote("happy", duration=0.05, with_action=False, with_sound=True, vocal_phrase="Yay")
        assert not mock_cli.anim_controller.play_audio.called
        assert len(computer_calls) == 4

        # Runtime switch to 'both' plays on both Cozmo and computer
        res_switch = await cozmo.set_audio_output("both")
        assert "'both'" in res_switch
        res_both_vol = await cozmo.set_volume(80)
        assert "computer speaker: 80%" in res_both_vol
        assert mock_cli.set_volume.called

        res_both_say = await cozmo.say_text("Both speakers", wait=True)
        assert mock_cli.anim_controller.play_audio.called
        assert len(computer_calls) == 5
        assert "computer speaker" in res_both_say

        # Invalid runtime switch returns clear error
        res_bad = await cozmo.set_audio_output("invalid_target")
        assert "Error:" in res_bad
    finally:
        cozmo.cozmo_client = None
        voice.set_audio_output(None)
        voice.set_computer_volume(100)
        if os.path.exists(wav_path):
            os.remove(wav_path)

