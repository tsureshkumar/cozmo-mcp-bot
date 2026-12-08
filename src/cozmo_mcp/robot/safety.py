"""
Cliff detection and edge-avoidance safety system for Cozmo robot.
Combines Cozmo's firmware-level cliff stop (EnableStopOnCliff) with a real-time
software CliffGuard that aborts active wheel drives, backs away safely from
table/desk edges, and blocks forward movement while an edge is detected.
"""

import os
import random
import threading
import time
from typing import Any, Dict, Optional

import pycozmo

_TRUTHY_VALUES = {"1", "true", "yes", "on"}
_FALSY_VALUES = {"0", "false", "no", "off"}


def _default_cliff_enabled_from_env() -> bool:
    val = os.environ.get("COZMO_CLIFF_PROTECTION", "").strip().lower()
    if val in _FALSY_VALUES:
        return False
    if val in _TRUTHY_VALUES:
        return True
    return True


def _default_auto_backup_from_env() -> bool:
    val = os.environ.get("COZMO_CLIFF_AUTO_BACKUP", "").strip().lower()
    if val in _FALSY_VALUES:
        return False
    if val in _TRUTHY_VALUES:
        return True
    return True


def send_enable_stop_on_cliff(cli: pycozmo.Client, enabled: bool) -> bool:
    """
    Send PyCozmo's firmware-level EnableStopOnCliff packet so Cozmo's onboard MCU
    immediately halts wheel motors on cliff detection.
    """
    try:
        if hasattr(cli, "conn") and cli.conn is not None:
            pkt = pycozmo.protocol_encoder.EnableStopOnCliff(enable=bool(enabled))
            cli.conn.send(pkt)
            return True
    except Exception:
        pass
    return False


class CliffGuard:
    """
    Real-time cliff and edge-avoidance controller for a connected PyCozmo client.
    """

    def __init__(
        self,
        enabled: Optional[bool] = None,
        auto_backup: Optional[bool] = None,
        backup_speed: float = 80.0,
        backup_duration: float = 0.45,
    ):
        self.enabled: bool = (
            _default_cliff_enabled_from_env() if enabled is None else bool(enabled)
        )
        self.auto_backup: bool = (
            _default_auto_backup_from_env() if auto_backup is None else bool(auto_backup)
        )
        self.backup_speed: float = abs(float(backup_speed))
        self.backup_duration: float = max(0.05, float(backup_duration))

        self._lock = threading.Lock()
        self._cli: Optional[pycozmo.Client] = None
        self._cliff_handler: Any = None
        self._state_handler: Any = None

        self._cliff_detected: bool = False
        self._cliff_data_raw: Optional[int] = None
        self._cliff_event_count: int = 0
        self._last_cliff_time: Optional[float] = None
        self._backing_up: bool = False

        # Event signaled whenever a cliff is detected while enabled
        self._abort_event = threading.Event()

    @property
    def is_attached(self) -> bool:
        with self._lock:
            return self._cli is not None and self._cliff_handler is not None

    @property
    def cliff_detected(self) -> bool:
        with self._lock:
            return self._cliff_detected

    def attach(self, cli: pycozmo.Client) -> None:
        """Bind to a connected PyCozmo client, enable firmware cliff-stop, and listen to cliff events."""
        with self._lock:
            if self._cli is not None and self._cli is not cli:
                self._detach_locked()
            self._cli = cli
            if self._cliff_handler is None:
                self._cliff_handler = cli.add_handler(
                    pycozmo.event.EvtCliffDetectedChange,
                    self._on_cliff_detected_change,
                )
            if self._state_handler is None:
                self._state_handler = cli.add_handler(
                    pycozmo.protocol_encoder.RobotState,
                    self._on_robot_state,
                )
            enabled = self.enabled

        send_enable_stop_on_cliff(cli, enabled)

    def detach(self) -> None:
        """Unregister cliff handlers and reset state."""
        with self._lock:
            self._detach_locked()
            self._cli = None
            self._cliff_detected = False
            self._cliff_data_raw = None
            self._abort_event.clear()

    def _detach_locked(self) -> None:
        if self._cli is not None:
            if self._cliff_handler is not None:
                try:
                    self._cli.del_handler(
                        pycozmo.event.EvtCliffDetectedChange, self._cliff_handler
                    )
                except Exception:
                    pass
                self._cliff_handler = None
            if self._state_handler is not None:
                try:
                    self._cli.del_handler(
                        pycozmo.protocol_encoder.RobotState, self._state_handler
                    )
                except Exception:
                    pass
                self._state_handler = None

    def configure(
        self,
        enabled: Optional[bool] = None,
        auto_backup: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Update cliff protection settings and sync EnableStopOnCliff with Cozmo."""
        with self._lock:
            if enabled is not None:
                self.enabled = bool(enabled)
                if not self.enabled:
                    self._abort_event.clear()
            if auto_backup is not None:
                self.auto_backup = bool(auto_backup)
            cli = self._cli
            cur_enabled = self.enabled

        if cli is not None:
            send_enable_stop_on_cliff(cli, cur_enabled)

        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "auto_backup": self.auto_backup,
                "attached": self._cli is not None and self._cliff_handler is not None,
                "cliff_detected": self._cliff_detected,
                "cliff_data_raw": self._cliff_data_raw,
                "cliff_event_count": self._cliff_event_count,
                "last_cliff_time": self._last_cliff_time,
            }

    def _on_robot_state(
        self, cli: pycozmo.Client, pkt: pycozmo.protocol_encoder.RobotState
    ) -> None:
        """Track raw cliff sensor reading and status bit from RobotState."""
        del cli
        cliff_flag = bool(
            getattr(pkt, "status", 0) & pycozmo.robot.RobotStatusFlag.CLIFF_DETECTED
        )
        raw_val = getattr(pkt, "cliff_data_raw", None)
        with self._lock:
            self._cliff_data_raw = raw_val
            if cliff_flag != self._cliff_detected:
                self._cliff_detected = cliff_flag

    def _on_cliff_detected_change(self, cli: pycozmo.Client, state: bool) -> None:
        """
        PyCozmo event callback for EvtCliffDetectedChange.
        Runs on PyCozmo receiver thread — stops motors immediately on cliff detection.
        """
        detected = bool(state)
        should_stop = False
        should_backup = False

        with self._lock:
            self._cliff_detected = detected
            if detected:
                self._cliff_event_count += 1
                self._last_cliff_time = time.time()
                if self.enabled and not self._backing_up:
                    # Do not treat being picked up into the air as a table-edge drive hazard
                    if not getattr(cli, "robot_picked_up", False):
                        self._abort_event.set()
                        should_stop = True
                        should_backup = self.auto_backup
            else:
                self._abort_event.clear()

        if should_stop:
            try:
                cli.stop_all_motors()
            except Exception:
                pass
            if should_backup:
                t = threading.Thread(
                    target=self._perform_auto_backup,
                    args=(cli,),
                    daemon=True,
                    name="CozmoCliffBackup",
                )
                t.start()

    def _perform_auto_backup(self, cli: pycozmo.Client) -> None:
        """Back away from a detected edge and turn left or right to recover."""
        with self._lock:
            if self._backing_up or not self.enabled:
                return
            self._backing_up = True
            speed = -self.backup_speed
            duration = self.backup_duration

        try:
            if getattr(cli, "robot_picked_up", False):
                return
            cli.drive_wheels(lwheel_speed=speed, rwheel_speed=speed, duration=None)
            time.sleep(duration)
            cli.stop_all_motors()
            time.sleep(0.05)
            # Turn left or right away from the edge, aborting if another cliff triggers
            if not getattr(cli, "robot_picked_up", False) and not self.cliff_detected:
                turn_dir = random.choice((-1.0, 1.0))
                turn_speed = 85.0 * turn_dir
                cli.drive_wheels(lwheel_speed=turn_speed, rwheel_speed=-turn_speed, duration=None)
                turn_end = time.monotonic() + 0.55
                while time.monotonic() < turn_end:
                    if self.cliff_detected or getattr(cli, "robot_picked_up", False):
                        break
                    time.sleep(0.05)
                cli.stop_all_motors()
        except Exception:
            pass
        finally:
            with self._lock:
                self._backing_up = False

    def safe_drive_wheels(
        self,
        cli: pycozmo.Client,
        left_speed: float,
        right_speed: float,
        duration: float,
    ) -> str:
        """
        Drive Cozmo's wheels for `duration` seconds while actively monitoring for cliffs.
        Aborts immediately and backs away if an edge is detected mid-drive.
        """
        duration = max(0.0, float(duration))
        is_forward_or_turn = left_speed > 0 or right_speed > 0

        with self._lock:
            enabled = self.enabled
            cliff_now = self._cliff_detected
            auto_backup = self.auto_backup

        if enabled and cliff_now and not getattr(cli, "robot_picked_up", False):
            if is_forward_or_turn:
                if auto_backup:
                    self._perform_auto_backup(cli)
                return (
                    "Blocked: cliff/edge currently detected! "
                    "Refused to drive forward off edge; backed away slightly."
                )

        # Clear any stale abort before starting a new drive
        if enabled:
            self._abort_event.clear()

        cli.drive_wheels(lwheel_speed=left_speed, rwheel_speed=right_speed, duration=None)

        if duration == 0.0:
            cli.stop_all_motors()
            return f"Moving wheels: left={left_speed}mm/s, right={right_speed}mm/s for {duration}s"

        start = time.monotonic()
        if enabled and is_forward_or_turn:
            # Wait interruptibly so EvtCliffDetectedChange can abort immediately
            aborted = self._abort_event.wait(timeout=duration)
            if aborted:
                elapsed = time.monotonic() - start
                try:
                    cli.stop_all_motors()
                except Exception:
                    pass
                # Wait briefly if background auto-backup is running
                if auto_backup:
                    time.sleep(self.backup_duration + 0.05)
                    return (
                        f"Stopped early after {elapsed:.2f}s: cliff/edge detected! "
                        "Backed away safely from the edge."
                    )
                return f"Stopped early after {elapsed:.2f}s: cliff/edge detected!"
        else:
            time.sleep(duration)

        try:
            cli.stop_all_motors()
        except Exception:
            pass
        return f"Moving wheels: left={left_speed}mm/s, right={right_speed}mm/s for {duration}s"


# Global singleton cliff guard used by server.py
cliff_guard = CliffGuard()


def attach_cliff_guard(cli: pycozmo.Client) -> None:
    """Attach the global cliff guard to a connected PyCozmo client."""
    cliff_guard.attach(cli)


def detach_cliff_guard() -> None:
    """Detach the global cliff guard."""
    cliff_guard.detach()


def safe_drive(
    cli: pycozmo.Client,
    left_speed: float,
    right_speed: float,
    duration: float,
) -> str:
    """Drive wheels through the global cliff guard."""
    return cliff_guard.safe_drive_wheels(cli, left_speed, right_speed, duration)
