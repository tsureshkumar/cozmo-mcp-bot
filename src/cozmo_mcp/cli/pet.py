"""
cli/pet.py — Autonomous cat-pet runner for Cozmo.

1. Listens for Cozmo Wi-Fi network (Cozmo_XXXXXX) and automatically connects.
2. Connects PyCozmo, enables color camera, cliff safety, cat pickup reactions, and gestures.
3. Runs CatAutonomyEngine completely autonomously (no user input required) for ~30 mins
   (paced by battery level), with persistent memory & learning.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from typing import Any, Dict, Optional

import pycozmo

from cozmo_mcp.brain.cat_pet import CatAutonomyEngine, PERSONA_PROFILES
from cozmo_mcp.brain.memory import CreatureMemory, DEFAULT_MEMORY_DIR
from cozmo_mcp.robot import gestures, pet, safety, voice, wifi


def _connect_robot(stop_event: threading.Event, ssid: Optional[str], password: Optional[str], wait_wifi: bool, wifi_poll: float) -> Optional[pycozmo.Client]:
    """Wait for Cozmo Wi-Fi (if enabled) and connect PyCozmo client."""
    if wait_wifi:
        res = wifi.wait_and_connect_cozmo_wifi(
            ssid=ssid,
            password=password,
            poll_interval=wifi_poll,
            stop_event=stop_event,
            on_status=lambda msg: print(f"[wifi] {msg}"),
        )
        if not res.get("connected"):
            return None

    if stop_event.is_set():
        return None

    cli = pycozmo.Client()
    cli.start()
    cli.connect()
    cli.wait_for_robot()
    cli.enable_camera(enable=True, color=True)
    return cli


def _detach_and_close(cli: Optional[pycozmo.Client]) -> None:
    if not cli:
        return
    for fn in (gestures.detach_gesture_watcher, pet.detach_pet_behavior, safety.detach_cliff_guard):
        try:
            fn()
        except Exception:
            pass
    try:
        cli.enable_camera(enable=False, color=False)
        cli.stop_all_motors()
        cli.disconnect()
        cli.stop()
    except Exception:
        pass


def _is_on_charger(cli: pycozmo.Client) -> bool:
    """Return True if Cozmo reports IS_ON_CHARGER or charging-level voltage."""
    try:
        status = getattr(cli, "robot_status", 0) or 0
        if status & pycozmo.robot.RobotStatusFlag.IS_ON_CHARGER:
            return True
    except Exception:
        pass
    bv = getattr(cli, "battery_voltage", None)
    return bool(bv is not None and float(bv) >= 4.35)


def _wait_until_off_charger(
    stop_event: threading.Event,
    ssid: Optional[str],
    poll_secs: float = 10.0,
) -> None:
    """Wait after docking until Cozmo powers off (Wi-Fi gone) or is removed from charger."""
    saw_wifi_down = False
    while not stop_event.is_set():
        stop_event.wait(poll_secs)
        if stop_event.is_set():
            break
        cozmo_ssids = wifi.scan_cozmo_ssids()
        matched = (ssid in cozmo_ssids) if ssid else bool(cozmo_ssids)
        if not matched:
            if not saw_wifi_down:
                print("[pet] Cozmo powered off on charger; waiting for Cozmo to return...", flush=True)
                saw_wifi_down = True
            continue
        if saw_wifi_down:
            # Cozmo came back online after powering off
            return
        # Still awake on charger: briefly probe whether it was lifted off
        # without enabling animations or procedural face (keeps eyes/screen off).
        probe_cli = None
        try:
            state_received = threading.Event()
            probe_cli = pycozmo.Client(
                enable_animations=False,
                enable_procedural_face=False,
            )
            probe_cli.add_handler(
                pycozmo.event.EvtRobotStateUpdated,
                lambda _cli: state_received.set(),
            )
            probe_cli.start()
            probe_cli.connect()
            probe_cli.wait_for_robot(timeout=5.0)
            state_received.wait(timeout=3.0)
            bv = float(getattr(probe_cli, "battery_voltage", 0.0) or 0.0)
            if state_received.is_set() and bv > 0.0 and not _is_on_charger(probe_cli):
                print("[pet] Cozmo removed from charger; resuming!", flush=True)
                return
        except Exception:
            pass
        finally:
            if probe_cli is not None:
                try:
                    probe_cli.disconnect()
                    probe_cli.stop()
                except Exception:
                    pass


def main(argv: Optional[list[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:
                pass
    parser = argparse.ArgumentParser(
        description="Run Cozmo as a completely autonomous cat pet with Wi-Fi auto-connect and persistent memory."
    )
    parser.add_argument("--ssid", default=None, help="Specific Cozmo Wi-Fi SSID (default: auto-detect Cozmo_*)")
    parser.add_argument("--wifi-password", default=None, help="Optional Wi-Fi password (or COZMO_WIFI_PASSWORD)")
    parser.add_argument("--wifi-poll", type=float, default=3.0, help="Seconds between Wi-Fi scans (default: 3.0)")
    parser.add_argument("--no-wifi-wait", action="store_true", help="Skip Wi-Fi scan/auto-connect and connect directly")
    parser.add_argument("--duration-mins", type=float, default=30.0, help="Target autonomous session minutes (0 = continuous, default: 30)")
    parser.add_argument("--interval", type=float, default=6.0, help="Base seconds between autonomous cat ticks (default: 6.0)")
    parser.add_argument("--provider", default=None, help="Brain provider from models.json (strata, ollama, mlx)")
    parser.add_argument("--model", default=None, help="Brain model ID override")
    parser.add_argument("--vision-provider", default=None, help="Vision provider from models.json (ollama, mlx)")
    parser.add_argument("--vision-model", default=None, help="Vision model ID override")
    parser.add_argument("--use-computer-speaker", action="store_true", help="Route Cozmo's voice to computer speaker")
    parser.add_argument(
        "--legible-voice",
        action="store_true",
        default=os.environ.get("COZMO_LEGIBLE_VOICE", "").strip().lower() in ("1", "true", "yes", "on"),
        help="Speak in a clear, normal-pitch voice instead of squeaky Cozmo pitch",
    )
    parser.add_argument(
        "--persona",
        choices=sorted(PERSONA_PROFILES.keys()),
        default=os.environ.get("COZMO_PERSONA", "cat").strip().lower() or "cat",
        help="Switchable personality with isolated memory (default: cat)",
    )
    parser.add_argument("--memory-dir", default=None, help="Directory for persistent memory (default: ~/.cozmo_mcp/memory/<persona>)")
    args = parser.parse_args(argv)

    if args.use_computer_speaker:
        voice.set_audio_output("computer")

    persona = args.persona if args.persona in PERSONA_PROFILES else "cat"
    mem_dir = args.memory_dir or os.path.join(str(DEFAULT_MEMORY_DIR), persona)

    stop_event = threading.Event()
    sig_count = 0

    def _handle_sig(signum, frame):
        nonlocal sig_count
        sig_count += 1
        stop_event.set()
        if sig_count == 2:
            raise KeyboardInterrupt
        if sig_count >= 3:
            os._exit(130)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    memory = CreatureMemory(base_dir=mem_dir)
    cli: Optional[pycozmo.Client] = None
    engine: Optional[CatAutonomyEngine] = None

    def _on_step(state: Dict[str, Any]) -> None:
        dec = state.get("decision") or {}
        batt = state.get("battery") or {}
        sess = state.get("session") or {}
        bv = batt.get("voltage")
        bp = batt.get("percent")
        bt = batt.get("tier", "?")
        batt_str = f"{bv:.2f}V/{bp}%({bt})" if bv is not None else f"?({bt})"
        rem = sess.get("remaining_minutes")
        rem_str = f"{rem:.1f}m left" if rem is not None else "continuous"
        obs = str(state.get("observation") or "")[:60]
        params = dec.get("params") or {}
        say = str(params.get("text") or "").strip()
        thought = str(dec.get("thought") or "").strip()[:70]
        extra = f" | say={say!r}" if say else ""
        if thought:
            extra += f" | thought={thought!r}"
        print(
            f"[{persona} #{state.get('tick')}] ({dec.get('mood', 'curious')}) "
            f"act={dec.get('action')} | batt={batt_str} | {rem_str} | saw={obs}{extra}",
            flush=True,
        )

    try:
        while not stop_event.is_set():
            print("[pet] Searching for Cozmo...")
            try:
                cli = _connect_robot(
                    stop_event=stop_event,
                    ssid=args.ssid,
                    password=args.wifi_password,
                    wait_wifi=not args.no_wifi_wait,
                    wifi_poll=args.wifi_poll,
                )
            except Exception as exc:
                print(f"[pet] Connection error: {exc}. Retrying in {args.wifi_poll:.0f}s...")
                stop_event.wait(args.wifi_poll)
                continue

            if not cli:
                break

            safety.attach_cliff_guard(cli)
            pet.attach_pet_behavior(cli)
            pet.pet_controller.configure(personality=PERSONA_PROFILES[persona]["pet_personality"])
            gestures.attach_gesture_watcher(cli)

            print(
                f"[pet] Cozmo connected! Starting '{persona}' brain "
                f"(session={args.duration_mins}m, memory={memory.base_dir})",
                flush=True,
            )

            engine = CatAutonomyEngine(
                cli=cli,
                memory=memory,
                session_minutes=args.duration_mins,
                base_interval=args.interval,
                brain_provider=args.provider,
                brain_model=args.model,
                vision_provider=args.vision_provider,
                vision_model=args.vision_model,
                on_step=_on_step,
                persona=persona,
                legible_voice=args.legible_voice,
            )
            st = engine.status()
            print(
                f"[pet] Brain={st.get('brain_backend')} | Vision={st.get('vision_backend')}",
                flush=True,
            )
            engine.start()

            on_charger_hits = 0
            placed_on_charger = False
            while engine.is_running() and not stop_event.is_set():
                # Check if PyCozmo client dropped connection
                conn = getattr(cli, "conn", None)
                if conn is not None and getattr(conn, "is_connected", True) is False:
                    print("[pet] Cozmo Wi-Fi/socket disconnected; reconnecting...", flush=True)
                    break
                if _is_on_charger(cli):
                    on_charger_hits += 1
                    if on_charger_hits >= 2:
                        print("[pet] Cozmo placed on charger — disconnecting until removed.", flush=True)
                        placed_on_charger = True
                        break
                else:
                    on_charger_hits = 0
                stop_event.wait(1.0)

            engine.stop()
            if placed_on_charger:
                try:
                    engine.dream()
                except Exception:
                    pass
            if engine._critical_shutdown_triggered or (
                args.duration_mins > 0 and engine.session_progress().get("remaining_minutes") == 0.0
            ):
                print("[pet] Autonomous session finished cleanly.")
                break

            _detach_and_close(cli)
            cli = None
            if placed_on_charger and not stop_event.is_set():
                _wait_until_off_charger(stop_event, args.ssid)

    except KeyboardInterrupt:
        print("\n[pet] Interrupted by user.")
    finally:
        if engine:
            engine.stop()
            try:
                dream_res = engine.dream()
                print("[pet] Memory dream consolidation:", dream_res)
            except Exception:
                pass
        _detach_and_close(cli)

    return 0


if __name__ == "__main__":
    sys.exit(main())
