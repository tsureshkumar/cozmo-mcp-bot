"""
Unit tests for Cozmo cliff detection and edge-avoidance safety system.
"""

import threading
import time
from unittest.mock import MagicMock
import pytest
import pycozmo

from cozmo_mcp.robot import safety
from cozmo_mcp import cozmo


class FakeCliffClient(pycozmo.event.Dispatcher):
    """Lightweight fake PyCozmo client with real Dispatcher and mock conn/motors."""

    def __init__(self):
        super().__init__()
        self.conn = MagicMock()
        self.robot_picked_up = False
        self.drive_wheels = MagicMock()
        self.stop_all_motors = MagicMock()


def test_attach_sends_firmware_enable_stop_on_cliff():
    """Attaching CliffGuard sends EnableStopOnCliff(enable=True) and detaches cleanly."""
    cli = FakeCliffClient()
    guard = safety.CliffGuard(enabled=True, auto_backup=True, backup_duration=0.05)

    guard.attach(cli)
    assert guard.is_attached is True
    assert cli.conn.send.called
    pkt = cli.conn.send.call_args.args[0]
    assert isinstance(pkt, pycozmo.protocol_encoder.EnableStopOnCliff)
    assert pkt.enable is True

    # Toggling disabled sends EnableStopOnCliff(enable=False)
    guard.configure(enabled=False)
    pkt2 = cli.conn.send.call_args.args[0]
    assert isinstance(pkt2, pycozmo.protocol_encoder.EnableStopOnCliff)
    assert pkt2.enable is False

    guard.detach()
    assert guard.is_attached is False
    assert len(cli.dispatch_handlers[pycozmo.event.EvtCliffDetectedChange]) == 0


def test_safe_drive_wheels_aborts_immediately_on_cliff():
    """Mid-drive EvtCliffDetectedChange aborts sleep, stops motors, and backs away."""
    cli = FakeCliffClient()
    guard = safety.CliffGuard(enabled=True, auto_backup=True, backup_speed=60.0, backup_duration=0.05)
    guard.attach(cli)

    def trigger_cliff_soon():
        time.sleep(0.06)
        cli.dispatch(pycozmo.event.EvtCliffDetectedChange, cli, True)

    t = threading.Thread(target=trigger_cliff_soon, daemon=True)
    t.start()

    start = time.monotonic()
    res = guard.safe_drive_wheels(cli, left_speed=120.0, right_speed=120.0, duration=3.0)
    elapsed = time.monotonic() - start
    t.join(timeout=1.0)

    try:
        assert "Stopped early" in res
        assert "cliff/edge detected" in res
        assert "Backed away safely" in res
        # Must abort well before the 3.0s requested drive duration
        assert elapsed < 0.8
        assert cli.stop_all_motors.called
        # Verify backup drive_wheels call used negative speed
        backup_calls = [
            c for c in cli.drive_wheels.call_args_list
            if c.kwargs.get("lwheel_speed", 0) < 0 and c.kwargs.get("rwheel_speed", 0) < 0
        ]
        assert len(backup_calls) >= 1
    finally:
        guard.detach()


def test_blocks_forward_drive_when_already_on_cliff_but_allows_reverse():
    """If cliff is already detected, forward drive is blocked while reverse is allowed."""
    cli = FakeCliffClient()
    guard = safety.CliffGuard(enabled=True, auto_backup=False, backup_duration=0.05)
    guard.attach(cli)

    try:
        cli.dispatch(pycozmo.event.EvtCliffDetectedChange, cli, True)
        assert guard.cliff_detected is True

        # Forward move is blocked
        res_fwd = guard.safe_drive_wheels(cli, left_speed=100.0, right_speed=100.0, duration=0.5)
        assert "Blocked:" in res_fwd
        assert not cli.drive_wheels.called

        # Reverse move is allowed so robot can back away
        res_rev = guard.safe_drive_wheels(cli, left_speed=-80.0, right_speed=-80.0, duration=0.05)
        assert "Moving wheels" in res_rev
        assert cli.drive_wheels.called
    finally:
        guard.detach()


def test_picked_up_robot_does_not_trigger_cliff_backup():
    """When Cozmo is picked up in the air, cliff sensor firing must NOT spin/backup wheels."""
    cli = FakeCliffClient()
    cli.robot_picked_up = True
    guard = safety.CliffGuard(enabled=True, auto_backup=True, backup_duration=0.05)
    guard.attach(cli)

    try:
        cli.dispatch(pycozmo.event.EvtCliffDetectedChange, cli, True)
        time.sleep(0.1)
        assert guard.cliff_detected is True
        assert not cli.drive_wheels.called
        assert not cli.stop_all_motors.called
    finally:
        guard.detach()


def test_robot_state_updates_cliff_raw_and_status():
    """RobotState packets update raw cliff data and cliff_detected flag."""
    cli = FakeCliffClient()
    guard = safety.CliffGuard(enabled=True)
    guard.attach(cli)

    try:
        pkt = pycozmo.protocol_encoder.RobotState(
            status=pycozmo.robot.RobotStatusFlag.CLIFF_DETECTED,
            cliff_data_raw=(42, 45, 50, 48),
        )
        cli.dispatch(pycozmo.protocol_encoder.RobotState, cli, pkt)

        status = guard.get_status()
        assert status["cliff_detected"] is True
        assert list(status["cliff_data_raw"]) == [42, 45, 50, 48]
    finally:
        guard.detach()


@pytest.mark.asyncio
async def test_server_cliff_tools_and_sequence_abort():
    """Verify server move_forward, set_cliff_protection, get_cliff_status, and sequence abort."""
    cli = FakeCliffClient()
    cozmo.cozmo_client = cli
    safety.attach_cliff_guard(cli)

    try:
        status = await cozmo.get_cliff_status()
        assert status["enabled"] is True
        assert status["attached"] is True

        # Simulate robot already at a cliff edge
        cli.dispatch(pycozmo.event.EvtCliffDetectedChange, cli, True)
        commands = [
            {"action": "move_forward", "speed": 100, "duration": 1.0},
            {"action": "move_forward", "speed": 100, "duration": 1.0},
        ]
        res_seq = await cozmo.execute_movement_sequence(commands)
        assert "Blocked:" in res_seq
        assert "Sequence aborted at step 1 due to cliff/edge detection" in res_seq
        assert "Step 2:" not in res_seq

        # Toggle cliff protection off and back on
        res_off = await cozmo.set_cliff_protection(enabled=False, auto_backup=False)
        assert "disabled" in res_off
        res_on = await cozmo.set_cliff_protection(enabled=True, auto_backup=True)
        assert "enabled" in res_on
    finally:
        safety.detach_cliff_guard()
        safety.cliff_guard.configure(enabled=True, auto_backup=True)
        cozmo.cozmo_client = None
