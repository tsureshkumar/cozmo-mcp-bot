"""
Unit tests for Cozmo hand gesture recognition, reactions, and MCP tools.
"""

import threading
import time
from unittest.mock import MagicMock
import PIL.Image
import PIL.ImageDraw
import pytest
import pycozmo

from cozmo_mcp.robot import gestures
from cozmo_mcp.robot import safety
from cozmo_mcp import cozmo, server
from cozmo_mcp.robot import voice

# Skin-tone RGB color that falls cleanly inside YCbCr skin bounds
SKIN_RGB = (220, 170, 135)
BG_RGB = (30, 40, 55)


class FakeGestureClient(pycozmo.event.Dispatcher):
    """Lightweight fake PyCozmo client with real Dispatcher for camera events."""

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
        self.enable_procedural_face = MagicMock()


def _make_moving_blob_frame(cx: int, cy: int, radius: int = 18) -> PIL.Image.Image:
    im = PIL.Image.new("RGB", (160, 120), BG_RGB)
    draw = PIL.ImageDraw.Draw(im)
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(240, 240, 240))
    return im


def _make_open_palm_frame() -> PIL.Image.Image:
    """Draw a synthetic 5-finger open palm silhouette in skin tone."""
    im = PIL.Image.new("RGB", (160, 120), BG_RGB)
    draw = PIL.ImageDraw.Draw(im)
    # Palm base
    draw.rounded_rectangle((52, 56, 108, 104), radius=10, fill=SKIN_RGB)
    # 5 spread fingers rising well above palm
    for fx in (52, 65, 78, 91, 104):
        draw.rounded_rectangle((fx - 3, 18, fx + 4, 62), radius=3, fill=SKIN_RGB)
    return im


def _make_fist_frame() -> PIL.Image.Image:
    """Draw a synthetic compact closed fist silhouette in skin tone."""
    im = PIL.Image.new("RGB", (160, 120), BG_RGB)
    draw = PIL.ImageDraw.Draw(im)
    draw.rounded_rectangle((56, 44, 104, 96), radius=10, fill=SKIN_RGB)
    return im


def _wait_until(predicate, timeout=3.0, step=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return False


def test_detect_wave_gesture():
    det = gestures.GestureDetector()
    # Oscillate hand left-right-left across center
    xs = [55, 80, 110, 82, 52, 85, 112]
    detected = []
    for i, x in enumerate(xs):
        g = det.process_frame(_make_moving_blob_frame(x, 60), timestamp=1.0 + i * 0.1)
        if g:
            detected.append(g)
    assert "wave" in detected


def test_detect_directional_swipes():
    cases = [
        ("swipe_right", [(30 + i * 16, 60) for i in range(6)]),
        ("swipe_left", [(130 - i * 16, 60) for i in range(6)]),
        ("swipe_up", [(80, 100 - i * 13) for i in range(6)]),
        ("swipe_down", [(80, 20 + i * 13) for i in range(6)]),
    ]
    for expected, coords in cases:
        det = gestures.GestureDetector()
        detected = []
        for i, (x, y) in enumerate(coords):
            g = det.process_frame(_make_moving_blob_frame(x, y), timestamp=10.0 + i * 0.08)
            if g:
                detected.append(g)
        assert expected in detected, f"Expected {expected}, got {detected}"


def test_detect_static_open_palm_and_fist():
    det_palm = gestures.GestureDetector()
    palm_im = _make_open_palm_frame()
    # Steady pose requires 2 consistent frames
    assert det_palm.process_frame(palm_im, timestamp=1.0) is None
    assert det_palm.process_frame(palm_im, timestamp=1.2) == "open_palm"

    det_fist = gestures.GestureDetector()
    fist_im = _make_fist_frame()
    assert det_fist.process_frame(fist_im, timestamp=1.0) is None
    assert det_fist.process_frame(fist_im, timestamp=1.2) == "fist"


def test_gesture_controller_watches_camera_and_reacts(monkeypatch):
    """GestureController reacts to camera wave frames and enforces cooldown."""
    spoken = []
    monkeypatch.setattr(gestures, "_speak_gesture_phrase", lambda cli, phrase, pitch=1.2: spoken.append(phrase))

    cli = FakeGestureClient()
    ctrl = gestures.GestureController(
        enabled=True,
        with_sound=True,
        with_motion=True,
        cooldown_sec=1.0,
        min_frame_interval=0.01,
    )
    ctrl.attach(cli)
    assert ctrl.is_attached is True

    try:
        for x in (50, 85, 115, 80, 48, 90, 118):
            cli.dispatch(pycozmo.event.EvtNewRawCameraImage, cli, _make_moving_blob_frame(x, 60))
            time.sleep(0.025)

        assert _wait_until(lambda: len(spoken) >= 1 and cli.set_lift_height.called)
        status = ctrl.get_status()
        assert status["last_gesture"] == "wave"
        assert status["gesture_count"] >= 1
        assert len(cli.anim_controller.queue.image_queue) > 0
    finally:
        ctrl.detach()
        assert ctrl.is_attached is False


def test_detect_gesture_once_and_reaction(monkeypatch):
    """detect_gesture_once captures a short burst, detects open_palm, and triggers stop/high-five."""
    spoken = []
    monkeypatch.setattr(gestures, "_speak_gesture_phrase", lambda cli, phrase, pitch=1.2: spoken.append(phrase))

    cli = FakeGestureClient()
    palm_im = _make_open_palm_frame()

    def push_frames():
        time.sleep(0.05)
        for _ in range(4):
            cli.dispatch(pycozmo.event.EvtNewRawCameraImage, cli, palm_im)
            time.sleep(0.03)

    t = threading.Thread(target=push_frames, daemon=True)
    t.start()
    res = gestures.detect_gesture_once(cli, timeout=1.5, max_frames=8, react=True)
    t.join(timeout=1.0)

    assert res["gesture"] == "open_palm"
    assert "open_palm" in res["reaction"]
    assert cli.stop_all_motors.called
    assert spoken == ["High five!"]


@pytest.mark.asyncio
async def test_server_gesture_tools_and_cli_flag():
    """Verify set_gesture_mode, get_gesture_status, detect_hand_gesture, and --gesture-mode."""
    cozmo.cozmo_client = None
    res_disc = await cozmo.detect_hand_gesture()
    assert "Not connected to Cozmo" in res_disc["error"]

    cli = FakeGestureClient()
    cozmo.cozmo_client = cli
    safety.attach_cliff_guard(cli)

    try:
        res_on = await cozmo.set_gesture_mode(enabled=True, with_sound=False, with_motion=True, cooldown=1.5)
        assert "enabled" in res_on
        assert "watching=True" in res_on

        status = await cozmo.get_gesture_status()
        assert status["enabled"] is True
        assert status["attached"] is True
        assert "wave" in status["supported_gestures"]

        res_off = await cozmo.set_gesture_mode(enabled=False)
        assert "disabled" in res_off
        assert "watching=False" in res_off

        server.configure_from_args(["--gesture-mode"])
        assert gestures.gesture_controller.enabled is True
    finally:
        gestures.detach_gesture_watcher()
        gestures.gesture_controller.configure(enabled=False, with_sound=True, with_motion=True, cooldown_sec=2.5)
        safety.detach_cliff_guard()
        cozmo.cozmo_client = None
