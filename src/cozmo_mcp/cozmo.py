"""
cozmo.py — Initial Anki Cozmo connection and FastMCP tool registrations.
"""

from __future__ import annotations

import asyncio
import threading
from io import BytesIO
from typing import Any, Callable, Optional

import pycozmo
from fastmcp import FastMCP
from fastmcp.utilities.types import Image


cozmo_client: Optional[pycozmo.Client] = None


async def _run_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return await asyncio.to_thread(fn, *args, **kwargs)


async def _run_connected(fn: Callable[[pycozmo.Client], Any], error_as_dict: bool = False) -> Any:
    if not cozmo_client:
        return {"error": "Cozmo is not connected"} if error_as_dict else "Cozmo is not connected"
    return await asyncio.to_thread(fn, cozmo_client)


def initialize_cozmo() -> str:
    global cozmo_client
    try:
        cli = pycozmo.Client()
        cli.start()
        cli.connect()
        cli.wait_for_robot()
        cli.enable_camera(enable=True, color=True)
        cozmo_client = cli
        return "Cozmo connected successfully"
    except Exception as exc:
        return f"Failed to connect to Cozmo: {exc}"


async def cleanup_cozmo() -> None:
    global cozmo_client
    if cozmo_client:
        try:
            await _run_sync(cozmo_client.disconnect)
            await _run_sync(cozmo_client.stop)
        except Exception:
            pass
        cozmo_client = None


async def connect_to_cozmo() -> str:
    """Establish connection to the Cozmo robot."""
    return await _run_sync(initialize_cozmo)


async def disconnect_cozmo() -> str:
    """Disconnect from Cozmo robot."""
    global cozmo_client
    if not cozmo_client:
        return "Already disconnected from Cozmo"
    await cleanup_cozmo()
    return "Cozmo disconnected successfully"


async def move_wheels(left_speed: float, right_speed: float, duration: float) -> str:
    """Move Cozmo's left and right wheels."""

    def _drive(cli: pycozmo.Client) -> str:
        ls = max(-200.0, min(200.0, float(left_speed)))
        rs = max(-200.0, min(200.0, float(right_speed)))
        dur = max(0.05, float(duration))
        cli.drive_wheels(lwheel_speed=ls, rwheel_speed=rs, duration=dur)
        return f"Moved wheels at L:{ls}, R:{rs} for {dur}s"

    return await _run_connected(_drive)


async def move_forward(speed: float = 50.0, duration: float = 1.0) -> str:
    """Move Cozmo forward or backward."""
    return await move_wheels(speed, speed, duration)


async def turn_in_place(speed: float = 50.0, duration: float = 1.0) -> str:
    """Turn Cozmo in place."""
    return await move_wheels(speed, -speed, duration)


async def set_head_angle(angle: float) -> str:
    """Set Cozmo's head angle in radians (-0.436 to 0.776)."""

    def _move(cli: pycozmo.Client) -> str:
        clamped = max(-0.436, min(0.776, float(angle)))
        cli.set_head_angle(clamped)
        return f"Set head angle to {clamped} radians"

    return await _run_connected(_move)


async def set_lift_height(height: float) -> str:
    """Set Cozmo's lift height in mm (32.0 to 92.0)."""

    def _move(cli: pycozmo.Client) -> str:
        clamped = max(32.0, min(92.0, float(height)))
        cli.set_lift_height(clamped)
        return f"Set lift height to {clamped}mm"

    return await _run_connected(_move)


async def stop_all_motors() -> str:
    """Stop all of Cozmo's motors."""

    def _stop(cli: pycozmo.Client) -> str:
        cli.stop_all_motors()
        return "All motors stopped"

    return await _run_connected(_stop)


def capture_image() -> Image:
    """Capture an image from Cozmo's camera."""
    if not cozmo_client:
        raise RuntimeError("Cozmo is not connected")

    holder: dict[str, Any] = {"image": None}
    event = threading.Event()

    def _on_img(_cli: pycozmo.Client, image: Any) -> None:
        holder["image"] = image
        event.set()

    cozmo_client.add_handler(pycozmo.event.EvtNewRawCameraImage, _on_img, one_shot=True)
    if not event.wait(timeout=3.0) or holder["image"] is None:
        raise TimeoutError("Timed out waiting for Cozmo camera image")

    buf = BytesIO()
    holder["image"].save(buf, format="PNG")
    return Image(data=buf.getvalue(), format="png")


async def read_sensors() -> dict:
    """Read current robot sensor state."""

    def _read(cli: pycozmo.Client) -> dict:
        holder: dict[str, Any] = {}
        event = threading.Event()

        def _on_state(_cli: pycozmo.Client, pkt: pycozmo.protocol_encoder.RobotState) -> None:
            holder["pkt"] = pkt
            event.set()

        cli.add_handler(pycozmo.protocol_encoder.RobotState, _on_state, one_shot=True)
        if not event.wait(timeout=2.0) or "pkt" not in holder:
            return {"error": "Failed to read sensor data"}

        pkt = holder["pkt"]
        return {
            "battery_voltage": pkt.battery_voltage,
            "head_angle": pkt.head_angle_rad,
            "lift_height": pkt.lift_height_mm,
            "left_wheel_speed": pkt.lwheel_speed_mmps,
            "right_wheel_speed": pkt.rwheel_speed_mmps,
            "pose_x": pkt.pose_x,
            "pose_y": pkt.pose_y,
            "pose_angle": pkt.pose_angle_rad,
            "status": pkt.status,
        }

    return await _run_connected(_read, error_as_dict=True)


async def set_backpack_lights(r: int, g: int, b: int) -> str:
    """Set Cozmo's backpack RGB lights."""

    def _lights(cli: pycozmo.Client) -> str:
        light = pycozmo.lights.Light(
            max(0, min(255, int(r))),
            max(0, min(255, int(g))),
            max(0, min(255, int(b))),
        )
        cli.set_backpack_lights_state(
            light1=light, light2=light, light3=light, light4=light, light5=light
        )
        return f"Set backpack lights to RGB({r}, {g}, {b})"

    return await _run_connected(_lights)


def register_tools(mcp: FastMCP) -> None:
    """Register initial Cozmo tools on a generic FastMCP instance."""
    for fn in (
        connect_to_cozmo,
        disconnect_cozmo,
        move_wheels,
        move_forward,
        turn_in_place,
        set_head_angle,
        set_lift_height,
        stop_all_motors,
        capture_image,
        read_sensors,
        set_backpack_lights,
    ):
        mcp.tool()(fn)
