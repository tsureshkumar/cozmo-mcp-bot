"""
Unit tests for Cozmo emote capability and expression tools.
"""

import pytest
from unittest.mock import MagicMock
import pycozmo

from cozmo_mcp.robot import emotes
from cozmo_mcp import cozmo


def test_get_available_emotions():
    available = emotes.get_available_emotions()
    assert isinstance(available, list)
    assert len(available) >= 25
    for key in ("happy", "sad", "angry", "surprise", "neutral", "confusion", "excited"):
        assert key in available


def test_generate_face_packets():
    # Test valid emotion
    packets, name = emotes.generate_face_packets("happy", duration=1.0, transition=True, reset_to_neutral=True)
    assert name == "Happiness"
    assert len(packets) == 30  # 30 fps * 1.0s = 30 frames
    for pkt in packets:
        assert isinstance(pkt, pycozmo.protocol_encoder.DisplayImage)

    # Test without transition
    packets_no_trans, _ = emotes.generate_face_packets("sad", duration=0.5, transition=False, reset_to_neutral=False)
    assert len(packets_no_trans) == 15

    # Test invalid emotion
    with pytest.raises(ValueError):
        emotes.generate_face_packets("non_existent_emotion_xyz")


@pytest.mark.asyncio
async def test_server_emote_disconnected():
    assert cozmo.cozmo_client is None
    res_emote = await cozmo.emote("happy")
    assert "Not connected to Cozmo" in res_emote

    res_expr = await cozmo.set_expression("surprise")
    assert "Not connected to Cozmo" in res_expr

    emotions_list = await cozmo.get_available_emotions()
    assert len(emotions_list) >= 25


@pytest.mark.asyncio
async def test_server_emote_connected():
    mock_cli = MagicMock()
    mock_cli.anim_controller = MagicMock()
    mock_cli.anim_controller.queue = MagicMock()
    mock_cli.anim_controller.queue.lock = MagicMock()
    mock_cli.anim_controller.queue.image_queue = []
    cozmo.cozmo_client = mock_cli

    try:
        # Test emote tool
        res_emote = await cozmo.emote(
            emotion="happy",
            duration=0.1,
            with_action=True,
            with_sound=True,
            vocal_phrase="I am happy"
        )
        assert "Emoted 'happy' successfully" in res_emote
        assert len(mock_cli.anim_controller.queue.image_queue) > 0
        assert mock_cli.drive_wheels.called
        assert mock_cli.set_head_angle.called
        assert mock_cli.set_lift_height.called

        # Test set_expression tool
        mock_cli.anim_controller.queue.image_queue.clear()
        res_expr = await cozmo.set_expression(expression="anger", duration=0.1)
        assert "Displaying 'Anger' expression" in res_expr
        assert len(mock_cli.anim_controller.queue.image_queue) > 0

        # Test sequence with emote
        commands = [
            {"action": "emote", "emotion": "surprise", "duration": 0.1, "with_action": False, "with_sound": False},
            {"action": "set_expression", "expression": "confusion", "duration": 0.1},
        ]
        res_seq = await cozmo.execute_movement_sequence(commands)
        assert "Emoted 'surprise'" in res_seq
        assert "Displaying 'Confusion'" in res_seq
    finally:
        cozmo.cozmo_client = None
