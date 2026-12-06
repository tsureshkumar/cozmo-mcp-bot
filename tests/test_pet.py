"""
Unit tests for Cozmo pet-like pickup/lift reactions and MCP pet mode controls.
"""

import time
import threading
from unittest.mock import MagicMock
import pytest
import pycozmo

from cozmo_mcp.robot import pet
from cozmo_mcp import cozmo, server
from cozmo_mcp.robot import voice


class FakeCozmoClient(pycozmo.event.Dispatcher):
    """Lightweight fake PyCozmo client with a real PyCozmo event Dispatcher."""

    def __init__(self):
        super().__init__()
        self.anim_controller = MagicMock()
        self.anim_controller.queue = MagicMock()
        self.anim_controller.queue.lock = threading.Lock()
        self.anim_controller.queue.image_queue = []
        self.stop_all_motors = MagicMock()
        self.set_head_angle = MagicMock()
        self.set_lift_height = MagicMock()
        self.drive_wheels = MagicMock()
        self.enable_procedural_face = MagicMock()


def _wait_until(predicate, timeout=3.0, step=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return False


def test_pickup_and_putdown_playful_reaction(monkeypatch):
    """Lifting Cozmo triggers face, body wiggles, and routed audio; putting down triggers landing."""
    spoken_calls = []

    def fake_play_audio(cli, wav_path, wait=True, output=None):
        spoken_calls.append((cli, wav_path, wait))
        return "Played audio on computer speaker"

    monkeypatch.setattr(voice, "play_audio", fake_play_audio)

    cli = FakeCozmoClient()
    ctrl = pet.PetBehaviorController(
        enabled=True,
        personality="playful",
        with_sound=True,
        with_motion=True,
        debounce_sec=0.0,
        held_idle_interval=5.0,
    )
    ctrl.attach(cli)
    assert ctrl.is_attached is True

    try:
        # Simulate Cozmo being lifted
        cli.dispatch(pycozmo.event.EvtRobotPickedUpChange, cli, True)
        assert ctrl.is_picked_up is True
        assert ctrl.pickup_count == 1

        assert _wait_until(lambda: len(spoken_calls) >= 1 and cli.drive_wheels.called)
        assert len(cli.anim_controller.queue.image_queue) > 0
        assert cli.set_head_angle.called
        assert cli.set_lift_height.called
        assert cli.stop_all_motors.called

        # Simulate Cozmo being placed back down
        prev_sounds = len(spoken_calls)
        cli.dispatch(pycozmo.event.EvtRobotPickedUpChange, cli, False)
        assert ctrl.is_picked_up is False

        assert _wait_until(lambda: len(spoken_calls) > prev_sounds)
        # Put-down sets lift back to resting height (35.0)
        lift_heights = [c.args[0] for c in cli.set_lift_height.call_args_list]
        assert 35.0 in lift_heights
    finally:
        ctrl.detach()
        assert ctrl.is_attached is False


def test_pickup_routes_to_computer_speaker_when_configured(monkeypatch):
    """When COZMO_AUDIO_OUTPUT=computer, lifting Cozmo plays pet sounds on computer speaker."""
    computer_played = []

    def fake_computer_play(wav_path, wait=True, volume=None):
        computer_played.append(wav_path)
        return "Played audio on computer speaker"

    monkeypatch.setenv("COZMO_AUDIO_OUTPUT", "computer")
    voice.set_audio_output(None)
    monkeypatch.setattr(voice, "play_audio_on_computer", fake_computer_play)

    cli = FakeCozmoClient()
    ctrl = pet.PetBehaviorController(
        enabled=True,
        personality="cuddly",
        debounce_sec=0.0,
        held_idle_interval=5.0,
    )
    ctrl.attach(cli)

    try:
        cli.dispatch(pycozmo.event.EvtRobotPickedUpChange, cli, True)
        assert _wait_until(lambda: len(computer_played) >= 1)
        assert not cli.anim_controller.play_audio.called
    finally:
        ctrl.detach()
        voice.set_audio_output(None)


def test_all_personalities_and_validation(monkeypatch):
    """Every supported personality executes cleanly and invalid personalities raise ValueError."""
    monkeypatch.setattr(pet, "_speak_pet_phrase", lambda cli, phrase, pitch=1.2: None)

    for personality in pet.VALID_PERSONALITIES:
        cli = FakeCozmoClient()
        ctrl = pet.PetBehaviorController(
            enabled=True,
            personality=personality,
            with_sound=True,
            with_motion=True,
            debounce_sec=0.0,
            held_idle_interval=5.0,
        )
        ctrl.attach(cli)
        try:
            cli.dispatch(pycozmo.event.EvtRobotPickedUpChange, cli, True)
            assert _wait_until(lambda: cli.set_lift_height.called and len(cli.anim_controller.queue.image_queue) > 0)
            if personality in ("cuddly", "grumpy"):
                assert not cli.drive_wheels.called
            else:
                assert _wait_until(lambda: cli.drive_wheels.called)
        finally:
            ctrl.detach()

    with pytest.raises(ValueError, match="Unknown pet personality"):
        pet.normalize_personality("ferocious_dragon")


def test_debounce_ignores_transient_blip(monkeypatch):
    """A very short pickup/putdown glitch shorter than debounce_sec does not run pickup motion."""
    spoken = []
    monkeypatch.setattr(pet, "_speak_pet_phrase", lambda cli, phrase, pitch=1.2: spoken.append(phrase))

    cli = FakeCozmoClient()
    ctrl = pet.PetBehaviorController(
        enabled=True,
        personality="playful",
        debounce_sec=0.4,
        held_idle_interval=5.0,
    )
    ctrl.attach(cli)

    try:
        cli.dispatch(pycozmo.event.EvtRobotPickedUpChange, cli, True)
        time.sleep(0.03)
        # Immediately put down before debounce completes
        cli.dispatch(pycozmo.event.EvtRobotPickedUpChange, cli, False)
        time.sleep(0.15)
        # Pickup drive_wheels air-kicking should never have run
        assert not cli.drive_wheels.called
    finally:
        ctrl.detach()


def test_disable_and_reenable_detaches_without_duplicates():
    """Disabling detaches EvtRobotPickedUpChange; re-enabling attaches cleanly once."""
    cli = FakeCozmoClient()
    ctrl = pet.PetBehaviorController(enabled=True, debounce_sec=0.0)
    ctrl.attach(cli)
    assert len(cli.dispatch_handlers[pycozmo.event.EvtRobotPickedUpChange]) == 1

    ctrl.configure(enabled=False)
    assert ctrl.is_attached is False
    assert len(cli.dispatch_handlers[pycozmo.event.EvtRobotPickedUpChange]) == 0

    ctrl.configure(enabled=True)
    assert ctrl.is_attached is True
    assert len(cli.dispatch_handlers[pycozmo.event.EvtRobotPickedUpChange]) == 1

    # Calling attach again on same client must not duplicate handler
    ctrl.attach(cli)
    assert len(cli.dispatch_handlers[pycozmo.event.EvtRobotPickedUpChange]) == 1
    ctrl.detach()


@pytest.mark.asyncio
async def test_server_pet_mode_tools_and_cli_flags():
    """Verify set_pet_mode, get_pet_mode, and CLI flags configure global pet controller."""
    cli = FakeCozmoClient()
    cozmo.cozmo_client = cli

    try:
        res_set = await cozmo.set_pet_mode(
            enabled=True,
            personality="cuddly",
            with_sound=True,
            with_motion=False,
        )
        assert "enabled" in res_set
        assert "cuddly" in res_set
        assert "listener_attached=True" in res_set

        status = await cozmo.get_pet_mode()
        assert status["enabled"] is True
        assert status["personality"] == "cuddly"
        assert status["with_motion"] is False
        assert status["attached"] is True
        assert "playful" in status["available_personalities"]

        res_bad = await cozmo.set_pet_mode(enabled=True, personality="invalid_mood")
        assert "Error:" in res_bad

        # CLI flags
        server.configure_from_args(["--no-pet-mode", "--pet-personality", "shy"])
        status_cli = await cozmo.get_pet_mode()
        assert status_cli["enabled"] is False
        assert status_cli["personality"] == "shy"
        assert status_cli["attached"] is False
    finally:
        pet.detach_pet_behavior()
        pet.pet_controller.configure(enabled=True, personality="playful", with_sound=True, with_motion=True)
        cozmo.cozmo_client = None
