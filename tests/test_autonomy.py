"""Unit tests for model_router.py, memory.py, and autonomy.py."""

import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from cozmo_mcp.brain import autonomy
from cozmo_mcp.brain import model_router
from cozmo_mcp.robot import speech_input
from cozmo_mcp.brain.memory import CreatureMemory


class TestModelRouter(unittest.TestCase):
    def test_loads_repo_models_json(self):
        cfg = model_router.load_models_config()
        providers = model_router.list_configured_providers(cfg)
        self.assertIn("strata", providers)
        self.assertIn("ollama", providers)
        self.assertIn("mlx", providers)

    def test_selects_strata_brain_and_ollama_vision_without_probe(self):
        cfg = model_router.load_models_config()
        brain = model_router.select_backend(role="brain", preferred_provider="strata", config=cfg, probe=False)
        self.assertIsNotNone(brain)
        self.assertEqual(brain["provider"], "strata")
        self.assertEqual(brain["model"], "qwen4-35b-a3b-ud-q8_k_xl")
        self.assertEqual(brain["api_key"], "strata-local")

        vision = model_router.select_backend(role="vision", preferred_provider="ollama", config=cfg, probe=False)
        self.assertIsNotNone(vision)
        self.assertEqual(vision["provider"], "ollama")
        self.assertEqual(vision["model"], "qwen3-vl:8b")
        self.assertTrue(vision["vision"])

    def test_candidate_urls_include_localhost_fallback(self):
        urls = model_router._candidate_base_urls("http://host.docker.internal:11434/v1")
        self.assertEqual(urls, ["http://host.docker.internal:11434/v1", "http://127.0.0.1:11434/v1"])

    def test_chat_completion_strips_think_tags(self):
        fake_resp = {"choices": [{"message": {"content": "<think>reasoning</think>\n{\"action\": \"idle\"}"}}]}
        with mock.patch("cozmo_mcp.brain.model_router._http_json", return_value=fake_resp):
            out = model_router.chat_completion(
                [{"role": "user", "content": "hi"}],
                backend={"model": "qwen4", "base_url": "http://127.0.0.1:8081/v1", "api_key": "k"},
            )
        self.assertEqual(out, '{"action": "idle"}')


class TestCreatureMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = CreatureMemory(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_soul_and_episodes_persistence(self):
        self.mem.update_soul(facts_to_add=["Loves red cubes"], increment_wake=True)
        self.mem.add_episode(observation="Red cube on desk", action="look_around", mood="curious")
        reloaded = CreatureMemory(self.tmp.name)
        soul = reloaded.get_soul()
        self.assertEqual(soul["stats"]["wake_count"], 1)
        self.assertIn("Loves red cubes", soul["facts"])
        eps = reloaded.get_recent_episodes(limit=5)
        self.assertEqual(len(eps), 1)
        self.assertEqual(eps[0]["action"], "look_around")

    def test_visual_memory_and_reflexes(self):
        self.mem.remember_visual("coffee_mug", "Blue ceramic mug")
        self.mem.remember_visual("coffee_mug", "Blue mug near keyboard")
        recalled = self.mem.recall_visual("mug", limit=3)
        self.assertEqual(len(recalled), 1)
        self.assertEqual(recalled[0]["count"], 2)

        rule = self.mem.add_reflex("picked_up", "emote", params={"emotion": "happy"})
        self.assertEqual(rule["trigger"], "picked_up")
        self.assertTrue(any(r["id"] == rule["id"] for r in self.mem.list_reflexes()))


class TestAutonomyEngine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = CreatureMemory(self.tmp.name)
        self.cli = mock.MagicMock()
        self.cli.battery_voltage = 4.0
        self.cli.head_angle = 0.0
        self.cli.lift_position = 0.0

    def tearDown(self):
        self.tmp.cleanup()

    def test_fast_reflex_fires_on_cliff(self):
        engine = autonomy.AutonomyEngine(self.cli, memory=self.mem, probe_backends=False)
        with mock.patch.object(
            engine,
            "_read_sensors",
            return_value={"cliff_detected": True, "is_picked_up": False, "low_battery": False},
        ):
            res = engine.step_once()
        self.assertEqual(res.get("reflex"), "cliff_stop")
        self.assertEqual(res["decision"]["action"], "emote")

    def test_cognitive_tick_uses_brain_and_records_memory(self):
        engine = autonomy.AutonomyEngine(
            self.cli, memory=self.mem, brain_provider="strata", probe_backends=False
        )
        fake_decision = json.dumps({
            "thought": "I see a bright desk.",
            "mood": "curious",
            "action": "look_around",
            "params": {"head_angle": 0.25, "label": "desk"},
            "memory_note": "Bright wooden desk",
        })
        with mock.patch.object(engine, "_read_sensors", return_value={"cliff_detected": False, "is_picked_up": False, "low_battery": False}), \
             mock.patch.object(engine, "_observe_camera", return_value="A bright wooden desk"), \
             mock.patch("cozmo_mcp.brain.model_router.chat_completion", return_value=fake_decision):
            res = engine.step_once()

        self.assertEqual(res["decision"]["action"], "look_around")
        self.cli.set_head_angle.assert_called_with(0.25)
        eps = self.mem.get_recent_episodes(limit=5)
        self.assertEqual(len(eps), 1)
        vis = self.mem.recall_visual("desk")
        self.assertEqual(len(vis), 1)

    def test_dream_consolidates_episodes(self):
        engine = autonomy.AutonomyEngine(
            self.cli, memory=self.mem, brain_provider="strata", probe_backends=False
        )
        self.mem.add_episode(observation="Saw a keyboard", action="look_around", mood="curious")
        dream_json = json.dumps({"facts": ["The desk has a keyboard"], "favorite_activity": "watching keys"})
        with mock.patch("cozmo_mcp.brain.model_router.chat_completion", return_value=dream_json):
            res = engine.dream()
        self.assertEqual(res["consolidated"], 1)
        self.assertIn("The desk has a keyboard", self.mem.get_soul()["facts"])
        self.assertEqual(self.mem.get_recent_episodes(unconsolidated_only=True), [])


class TestHandsfreeSpeech(unittest.TestCase):
    def test_pcm16_rms(self):
        silence = struct.pack("<10h", *([0] * 10))
        loud = struct.pack("<10h", *([1000] * 10))
        self.assertEqual(speech_input._pcm16_rms(silence), 0.0)
        self.assertAlmostEqual(speech_input._pcm16_rms(loud), 1000.0, places=2)

    def test_listen_for_utterance_skips_silence_in_fallback(self):
        def _write_silent(path, duration=3.0, device=None):
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x00\x00" * 1600)
            return "mock-mic"

        with mock.patch.dict("sys.modules", {"sounddevice": None}), \
             mock.patch("cozmo_mcp.robot.speech_input.record_microphone_to_wav", side_effect=_write_silent), \
             mock.patch("cozmo_mcp.robot.speech_input.transcribe_wav_with_whisper") as mock_tr:
            res = speech_input.listen_for_utterance(energy_threshold=250.0)
        self.assertEqual(res["text"], "")
        self.assertEqual(res["whisper_backend"], "skipped-silence")
        mock_tr.assert_not_called()

    def test_listen_for_utterance_transcribes_speech_in_fallback(self):
        def _write_speech(path, duration=3.0, device=None):
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(struct.pack("<1600h", *([2000] * 1600)))
            return "mock-mic"

        with mock.patch.dict("sys.modules", {"sounddevice": None}), \
             mock.patch("cozmo_mcp.robot.speech_input.record_microphone_to_wav", side_effect=_write_speech), \
             mock.patch("cozmo_mcp.robot.speech_input.transcribe_wav_with_whisper", return_value={"text": "hello cozmo", "backend": "faster-whisper"}):
            res = speech_input.listen_for_utterance(energy_threshold=250.0)
        self.assertEqual(res["text"], "hello cozmo")
        self.assertGreater(res["rms"], 1500.0)


class TestWebSearchAction(unittest.TestCase):
    def test_handle_natural_command_runs_web_search_and_summarizes(self):
        fake_mod = mock.MagicMock()
        stubs = {}
        for name in ("PIL", "PIL.Image", "PIL.ImageDraw", "PIL.ImageFont", "pycozmo", "pycozmo.procedural_face", "pycozmo.expressions", "numpy"):
            try:
                __import__(name)
            except ImportError:
                stubs[name] = fake_mod

        with mock.patch.dict("sys.modules", stubs):
            from cozmo_mcp.brain import conversation

            cli = mock.MagicMock()
            first_llm = json.dumps({
                "mood": "curious",
                "action": "web_search",
                "params": {"query": "weather now"},
                "reply": "Let me check!",
            })
            second_llm = json.dumps({
                "mood": "happy",
                "action": "none",
                "params": {},
                "reply": "It is 65 degrees and sunny right now!",
            })
            with mock.patch("cozmo_mcp.brain.conversation._chat_with_llm", side_effect=[first_llm, second_llm]), \
                 mock.patch("cozmo_mcp.brain.conversation._web_search", return_value="San Francisco: +65°F Sunny") as mock_ws, \
                 mock.patch("cozmo_mcp.brain.conversation.speak_reply"):
                # Disabled by default
                conversation.set_web_search_enabled(False)
                disabled_res = conversation.handle_natural_command(cli, "What is the weather now?", speak=True)
                mock_ws.assert_not_called()
                self.assertEqual(disabled_res["action"], "chat")

            with mock.patch("cozmo_mcp.brain.conversation._chat_with_llm", side_effect=[first_llm, second_llm]), \
                 mock.patch("cozmo_mcp.brain.conversation._web_search", return_value="San Francisco: +65°F Sunny") as mock_ws, \
                 mock.patch("cozmo_mcp.brain.conversation.speak_reply"):
                conversation.set_web_search_enabled(True)
                try:
                    res = conversation.handle_natural_command(cli, "What is the weather now?", speak=True)
                finally:
                    conversation.set_web_search_enabled(False)

            mock_ws.assert_called_once_with("weather now")
            self.assertEqual(res["action"], "web_search")
            self.assertEqual(res["mood"], "happy")
            self.assertEqual(res["reply"], "It is 65 degrees and sunny right now!")


if __name__ == "__main__":
    unittest.main()
