"""
Unit tests for Cozmo big text OLED display capability and MCP tools.
"""

import pytest
from unittest.mock import MagicMock
import pycozmo

from cozmo_mcp.robot import display
from cozmo_mcp import cozmo


def _count_lit_pixels(im):
    """Count number of lit (non-zero) pixels in a binary PIL image."""
    hist = im.histogram()
    return sum(hist[1:])


def test_render_short_big_static_text():
    packets, info = display.generate_text_packets("HI", duration=1.0)
    assert info["mode_used"] == "static"
    assert info["lines"] == ["HI"]
    assert info["font_size"] >= 60
    assert len(packets) == 30  # 30 fps * 1.0s
    assert all(isinstance(p, pycozmo.protocol_encoder.DisplayImage) for p in packets)

    im = display.render_static_text_image(["HI"], font_size=info["font_size"])
    assert im.size == (128, 32)
    assert im.mode == "1"
    lit = _count_lit_pixels(im)
    assert lit > 100


def test_auto_wraps_medium_text_to_two_big_lines():
    packets, info = display.generate_text_packets("GOOD MORNING", duration=0.5)
    assert info["mode_used"] == "static"
    assert info["lines"] == ["GOOD", "MORNING"]
    assert info["font_size"] >= display.MIN_STATIC_MULTI_LINE_SIZE
    assert len(packets) == 15


def test_explicit_newlines_preserved():
    packets, info = display.generate_text_packets("HAPPY\nBIRTHDAY!", duration=0.5)
    assert info["mode_used"] == "static"
    assert info["lines"] == ["HAPPY", "BIRTHDAY!"]
    assert len(packets) == 15


def test_auto_scrolls_long_text_big():
    long_msg = "Hello everyone! Welcome to Cozmo MCP!"
    packets, info = display.generate_text_packets(long_msg)
    assert info["mode_used"] == "scroll"
    assert info["font_size"] >= 45
    assert len(packets) > 60
    assert info["duration"] > 2.0
    assert all(isinstance(p, pycozmo.protocol_encoder.DisplayImage) for p in packets)
    # Frames should animate across the screen (not all identical)
    unique_payloads = {bytes(p.image) for p in packets}
    assert len(unique_payloads) > 20


def test_explicit_modes_and_aliases():
    _, info_marquee = display.generate_text_packets("YO", mode="marquee", duration=1.0)
    assert info_marquee["mode_used"] == "scroll"
    assert info_marquee["num_frames"] == 30

    _, info_fit = display.generate_text_packets(
        "A longer sentence forced to fit statically",
        mode="fit",
        duration=0.5,
    )
    assert info_fit["mode_used"] == "static"
    assert info_fit["num_frames"] == 15

    with pytest.raises(ValueError, match="Unknown display mode"):
        display.generate_text_packets("HI", mode="diagonal")


def test_invert_flips_polarity():
    im_normal = display.render_static_text_image(["HI"], font_size=60, invert=False)
    im_inverted = display.render_static_text_image(["HI"], font_size=60, invert=True)

    total_pixels = 128 * 32
    lit_normal = _count_lit_pixels(im_normal)
    lit_inverted = _count_lit_pixels(im_inverted)
    assert lit_normal + lit_inverted == total_pixels
    assert lit_inverted > lit_normal


def test_scroll_loops_when_duration_exceeds_one_pass():
    frames, info = display.render_scroll_frames("COZMO", scroll_speed=120.0, duration=5.0)
    assert info["mode_used"] == "scroll"
    assert len(frames) == 150  # 30 fps * 5.0s
    # Verify text is visible both early and late in the looped sequence
    assert any(_count_lit_pixels(f) > 50 for f in frames[:45])
    assert any(_count_lit_pixels(f) > 50 for f in frames[-45:])


def test_empty_text_and_invalid_font():
    with pytest.raises(ValueError, match="cannot be empty"):
        display.generate_text_packets("")

    with pytest.raises(ValueError, match="cannot be empty"):
        display.generate_text_packets("   \n\t  ")

    with pytest.raises(FileNotFoundError):
        display.generate_text_packets("HI", font_path="/nonexistent/path/font.ttf")


def test_queue_frame_cap():
    packets, info = display.generate_text_packets("HI", duration=500.0)
    assert len(packets) == display.MAX_QUEUE_FRAMES
    assert info["truncated"] is True


def test_display_and_clear_on_cozmo_client():
    mock_cli = MagicMock()
    mock_cli.anim_controller.queue.lock = MagicMock()
    mock_cli.anim_controller.queue.image_queue = []

    # Default reset_to_neutral=True enables procedural face
    msg, info = display.display_text_on_cozmo(mock_cli, "HELLO", duration=0.5, reset_to_neutral=True)
    assert "HELLO" in msg
    assert info["num_frames"] == 15
    assert len(mock_cli.anim_controller.queue.image_queue) == 15
    mock_cli.enable_procedural_face.assert_called_with(True)

    # reset_to_neutral=False disables procedural face so text stays on screen
    mock_cli.reset_mock()
    mock_cli.anim_controller.queue.image_queue = []
    msg_hold, _ = display.display_text_on_cozmo(mock_cli, "STAY", duration=0.5, reset_to_neutral=False)
    assert "holding on screen" in msg_hold
    mock_cli.enable_procedural_face.assert_called_with(False)

    # clear_display with restore_face=True
    mock_cli.reset_mock()
    res_restore = display.clear_display_on_cozmo(mock_cli, restore_face=True)
    assert "restored normal face" in res_restore
    assert len(mock_cli.anim_controller.queue.image_queue) == 0
    mock_cli.enable_procedural_face.assert_called_with(True)

    # clear_display with restore_face=False
    mock_cli.reset_mock()
    res_blank = display.clear_display_on_cozmo(mock_cli, restore_face=False)
    assert "blank" in res_blank
    mock_cli.enable_procedural_face.assert_called_with(False)
    mock_cli.clear_screen.assert_called_once()


@pytest.mark.asyncio
async def test_server_display_tools_disconnected():
    cozmo.cozmo_client = None
    res_disp = await cozmo.display_text("HELLO")
    assert "Not connected to Cozmo" in res_disp

    res_clear = await cozmo.clear_display()
    assert "Not connected to Cozmo" in res_clear


@pytest.mark.asyncio
async def test_server_display_tools_connected():
    mock_cli = MagicMock()
    mock_cli.anim_controller = MagicMock()
    mock_cli.anim_controller.queue = MagicMock()
    mock_cli.anim_controller.queue.lock = MagicMock()
    mock_cli.anim_controller.queue.image_queue = []
    cozmo.cozmo_client = mock_cli

    try:
        # Empty text rejected cleanly
        res_empty = await cozmo.display_text("   ")
        assert "Error: Text to display cannot be empty" in res_empty

        # Short big static text with wait=True
        res_hi = await cozmo.display_text("HI!", duration=0.1, wait=True)
        assert 'Displaying "HI!"' in res_hi
        assert "static" in res_hi
        assert len(mock_cli.anim_controller.queue.image_queue) == 3

        # Forced scroll with invert
        mock_cli.anim_controller.queue.image_queue.clear()
        res_scroll = await cozmo.display_text(
            "BIG MARQUEE",
            duration=0.3,
            mode="scroll",
            invert=True,
            reset_to_neutral=False,
        )
        assert "scrolling" in res_scroll
        assert "holding on screen" in res_scroll
        assert len(mock_cli.anim_controller.queue.image_queue) == 9
        mock_cli.enable_procedural_face.assert_called_with(False)

        # Clear display tool
        res_clear = await cozmo.clear_display(restore_face=True)
        assert "restored normal face" in res_clear
        assert len(mock_cli.anim_controller.queue.image_queue) == 0

        # Movement sequence integration
        commands = [
            {"action": "display_text", "text": "GO!", "duration": 0.1},
            {"action": "clear_display", "restore_face": True},
        ]
        res_seq = await cozmo.execute_movement_sequence(commands)
        assert 'Displaying "GO!"' in res_seq
        assert "restored normal face" in res_seq
    finally:
        cozmo.cozmo_client = None
