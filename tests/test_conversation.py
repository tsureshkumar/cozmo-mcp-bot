"""
Unit tests for Mac mic + Whisper STT, voice-cloned TTS config,
and natural-conversation Cozmo commands ("Patrol the desk",
"Look at what I'm holding", "Go to sleep", "Wake up").
"""

import json
import os
import tempfile
import threading
from unittest.mock import MagicMock
import PIL.Image
import pytest
import pycozmo

from cozmo_mcp.brain import conversation
from cozmo_mcp.robot import safety
from cozmo_mcp import cozmo
from cozmo_mcp.robot import speech_input
from cozmo_mcp.robot import voice


class FakeConvoClient(pycozmo.event.Dispatcher):
    def __init__(self):
        super().__init__()
        self.conn = MagicMock()
        self.robot_picked_up = False
        self.anim_controller = MagicMock()
        self.anim_controller.queue = MagicMock()
        self.anim_controller.queue.lock = threading.Lock()
        self.anim_controller.queue.image_queue = []
        self.stop_all_motors = MagicMock()
        self.set_head_angle = MagicMock()
        self.set_lift_height = MagicMock()
        self.drive_wheels = MagicMock()
        self.enable_camera = MagicMock()
        self.enable_procedural_face = MagicMock()


def test_voice_clone_reference_config(monkeypatch, tmp_path):
    ref_file = tmp_path / "cozmo_ref.wav"
    ref_file.write_bytes(b"RIFFdemo")

    monkeypatch.delenv("COZMO_VOICE_CLONE_REF", raising=False)
    voice.set_voice_clone_reference(None)

    try:
        assert voice.get_voice_clone_reference() is None
        assert voice.set_voice_clone_reference(str(ref_file)) == str(ref_file)
        assert voice.get_voice_clone_reference() == str(ref_file)

        voice.set_voice_clone_reference(None)
        assert voice.get_voice_clone_reference() is None

        with pytest.raises(FileNotFoundError):
            voice.set_voice_clone_reference(str(tmp_path / "missing.wav"))
    finally:
        voice.set_voice_clone_reference(None)


def test_listen_and_transcribe_orchestration(monkeypatch):
    def fake_record(wav_path, duration=4.0, sample_rate=16000, device=None):
        with open(wav_path, "wb") as f:
            f.write(b"RIFF" + b"\x00" * 60)
        return "ffmpeg (avfoundation)"

    def fake_transcribe(wav_path, model_name="base", language="en"):
        assert os.path.exists(wav_path)
        return {"text": "Patrol the desk", "backend": "faster-whisper"}

    monkeypatch.setattr(speech_input, "record_microphone_to_wav", fake_record)
    monkeypatch.setattr(speech_input, "transcribe_wav_with_whisper", fake_transcribe)

    res = speech_input.listen_and_transcribe(duration=2.5, model_name="tiny", language="en")
    assert res["text"] == "Patrol the desk"
    assert res["whisper_backend"] == "faster-whisper"
    assert res["mic_backend"] == "ffmpeg (avfoundation)"


def test_patrol_desk_with_cliff_avoidance(monkeypatch):
    cli = FakeConvoClient()
    safety.attach_cliff_guard(cli)
    monkeypatch.setattr(conversation, "speak_reply", lambda c, t, wait=True: "")

    call_count = {"n": 0}

    def fake_safe_drive(c, left_speed, right_speed, duration):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return "Stopped early after 0.30s: cliff/edge detected! Backed away safely from the edge."
        return f"Moving wheels: left={left_speed}mm/s, right={right_speed}mm/s for {duration}s"

    monkeypatch.setattr(safety.cliff_guard, "safe_drive_wheels", fake_safe_drive)

    try:
        res = conversation.handle_natural_command(cli, "Patrol the desk", speak=True)
        assert res["action"] == "patrol_desk"
        assert res["edges_avoided"] == 1
        assert res["legs"] >= 1
        assert cli.stop_all_motors.called
    finally:
        safety.detach_cliff_guard()


def test_look_at_held_object(monkeypatch):
    cli = FakeConvoClient()
    spoken = []
    monkeypatch.setattr(conversation, "speak_reply", lambda c, t, wait=True: spoken.append(t) or "ok")
    monkeypatch.setattr(conversation, "_describe_image_with_vision_llm", lambda im, p: None)

    red_img = PIL.Image.new("RGB", (320, 240), (220, 40, 40))

    def fake_capture(c, timeout=2.0):
        return red_img

    monkeypatch.setattr(conversation, "_capture_camera_pil", fake_capture)

    res = conversation.handle_natural_command(cli, "Look at what I'm holding", speak=True)
    assert res["action"] == "look_at_held_object"
    assert "reddish" in res["description"]
    assert len(spoken) == 1
    assert cli.set_head_angle.called
    assert len(cli.anim_controller.queue.image_queue) > 0


def test_go_to_sleep_and_wake_up(monkeypatch):
    cli = FakeConvoClient()
    spoken = []
    monkeypatch.setattr(conversation, "speak_reply", lambda c, t, wait=True: spoken.append(t) or "ok")

    res_sleep = conversation.handle_natural_command(cli, "Go to sleep", speak=True)
    assert res_sleep["action"] == "go_to_sleep"
    assert "Goodnight" in spoken[0]
    cli.enable_camera.assert_called_with(enable=False, color=False)
    cli.set_head_angle.assert_called_with(-0.4)
    cli.set_lift_height.assert_called_with(32.0)

    res_wake = conversation.handle_natural_command(cli, "Wake up", speak=True)
    assert res_wake["action"] == "wake_up"
    cli.enable_camera.assert_called_with(enable=True, color=True)
    assert "Good morning" in spoken[1]


@pytest.mark.asyncio
async def test_server_voice_conversation_and_camera_tools(monkeypatch):
    cli = FakeConvoClient()
    cozmo.cozmo_client = cli
    safety.attach_cliff_guard(cli)
    monkeypatch.setattr(conversation, "speak_reply", lambda c, t, wait=True: "ok")
    monkeypatch.setattr(
        speech_input,
        "listen_and_transcribe",
        lambda duration=4.0, model_name="base", language="en", device=None: {
            "text": "Go to sleep",
            "whisper_backend": "faster-whisper",
            "mic_backend": "sounddevice",
            "duration": duration,
        },
    )

    try:
        res_cam = await cozmo.set_camera(enabled=False, color=False)
        assert "disabled (grayscale)" in res_cam
        cli.enable_camera.assert_called_with(enable=False, color=False)

        res_listen = await cozmo.listen_and_respond(duration=2.0)
        assert res_listen["transcript"] == "Go to sleep"
        assert res_listen["action"] == "go_to_sleep"
        assert res_listen["whisper_backend"] == "faster-whisper"

        res_wake = await cozmo.wake_up()
        assert res_wake["action"] == "wake_up"
    finally:
        safety.detach_cliff_guard()
        cozmo.cozmo_client = None


def test_local_ollama_auto_discovery_and_memory(monkeypatch):
    """Verify Ollama auto-discovery, multi-turn history, and [mood] OLED expression parsing."""
    conversation.configure_llm(provider=None, model=None, base_url=None, clear_history=True)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    chat_requests = []

    class FakeResponse:
        def __init__(self, obj):
            self._data = json.dumps(obj).encode("utf-8")

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=10):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/api/tags"):
            return FakeResponse({"models": [{"name": "nomic-embed-text:latest"}, {"name": "llama3.2:latest"}]})
        if url.endswith("/api/chat"):
            body = json.loads(req.data.decode("utf-8"))
            chat_requests.append(body)
            return FakeResponse({"message": {"content": "[excited] I love pizza too! What toppings do you like?"}})
        raise RuntimeError(f"Unexpected URL: {url}")

    monkeypatch.setattr(conversation.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(conversation, "speak_reply", lambda c, t, wait=True: "ok")

    cli = FakeConvoClient()
    try:
        status = conversation.get_llm_status()
        assert status["connected"] is True
        assert status["provider"] == "ollama"
        assert status["model"] == "llama3.2:latest"

        res1 = conversation.handle_natural_command(cli, "My favorite food is pizza", speak=True)
        assert res1["action"] == "chat"
        assert res1["mood"] == "excitement" or res1["mood"] == "excited"
        assert res1["reply"] == "I love pizza too! What toppings do you like?"
        assert len(cli.anim_controller.queue.image_queue) > 0

        # Second turn includes prior conversation history
        conversation.handle_natural_command(cli, "I like pepperoni", speak=True)
        assert len(chat_requests) == 2
        roles = [m["role"] for m in chat_requests[1]["messages"]]
        assert roles == ["system", "user", "assistant", "user"]
    finally:
        conversation.configure_llm(provider=None, model=None, base_url=None, clear_history=True)


def test_local_openai_compat_lmstudio_discovery(monkeypatch):
    """Verify LM Studio / llama.cpp OpenAI-compatible local server discovery and chat."""
    conversation.configure_llm(provider="openai_compat", model=None, base_url="http://localhost:1234/v1", clear_history=True)

    class FakeResponse:
        def __init__(self, obj):
            self._data = json.dumps(obj).encode("utf-8")

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=10):
        url = req.full_url
        if url == "http://localhost:1234/v1/models":
            return FakeResponse({"data": [{"id": "qwen2.5-7b-instruct"}]})
        if url == "http://localhost:1234/v1/chat/completions":
            return FakeResponse({"choices": [{"message": {"content": "Beep! Ready to roll!"}}]})
        raise RuntimeError(f"Unexpected URL: {url}")

    monkeypatch.setattr(conversation.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(conversation, "speak_reply", lambda c, t, wait=True: "ok")

    try:
        res = conversation.handle_natural_command(None, "How are you?", speak=False)
        assert res["action"] == "chat"
        assert res["reply"] == "Beep! Ready to roll!"
    finally:
        conversation.configure_llm(provider=None, model=None, base_url=None, clear_history=True)


@pytest.mark.asyncio
async def test_server_llm_config_tools_and_no_parroting(monkeypatch):
    """Verify set_llm_config, get_llm_status, and that missing LLM does not parrot input."""
    conversation.configure_llm(provider=None, model=None, base_url=None, clear_history=True)
    monkeypatch.setattr(conversation, "detect_active_llm", lambda: {"provider": None, "model": None, "base_url": None})
    monkeypatch.setattr(conversation, "speak_reply", lambda c, t, wait=True: "ok")

    res = await cozmo.voice_command("Tell me a joke", speak_reply=False)
    assert res["action"] == "no_llm"
    assert "Tell me a joke" not in res["reply"]

    status = await cozmo.get_llm_status()
    assert status["connected"] is False

    await cozmo.set_llm_config(provider="ollama", model="llama3.2", base_url="http://localhost:11434", clear_history=True)
    assert conversation._llm_config["provider"] == "ollama"
    assert conversation._llm_config["model"] == "llama3.2"
    conversation.configure_llm(provider=None, model=None, base_url=None, clear_history=True)


@pytest.mark.asyncio
async def test_mcp_roleplay_start_conversation_and_cozmo_respond(monkeypatch):
    """Verify start_conversation, cozmo_respond, and cozmo_conversation_mode prompt."""
    cli = FakeConvoClient()
    cozmo.cozmo_client = cli

    monkeypatch.setattr(
        speech_input,
        "listen_and_transcribe",
        lambda duration=4.0, model_name="base", language="en", device=None: {
            "text": "Hey Cozmo, patrol the desk!",
            "whisper_backend": "faster-whisper",
            "mic_backend": "sounddevice",
            "duration": duration,
        },
    )
    monkeypatch.setattr(voice, "play_audio", lambda c, p, wait=True, output=None: "Played")

    try:
        # Prompt returns roleplay instructions
        prompt_text = cozmo.cozmo_conversation_mode()
        assert "Roleplay AS Cozmo" in prompt_text
        assert "start_conversation" in prompt_text

        # start_conversation greets, emotes, and listens on mic
        res_start = await cozmo.start_conversation(
            greeting="Hi! I'm Cozmo!",
            listen_duration=0.5,
        )
        assert res_start["status"] == "conversation_started"
        assert res_start["user_said"] == "Hey Cozmo, patrol the desk!"
        assert len(cli.anim_controller.queue.image_queue) > 0

        # cozmo_respond emotes, speaks, and displays text on OLED
        cli.anim_controller.queue.image_queue.clear()
        res_resp = await cozmo.cozmo_respond(
            speech="On it! Checking the desk edges!",
            emotion="excited",
            display_text_msg="PATROL",
            with_action=False,
            wait=False,
        )
        assert "Cozmo responded (excited)" in res_resp
        assert "PATROL" in res_resp
        assert len(cli.anim_controller.queue.image_queue) > 0
    finally:
        cozmo.cozmo_client = None
