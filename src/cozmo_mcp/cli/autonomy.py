"""
cozmo_autonomy.py — Standalone GrowBot-style autonomous runner + live chat for Cozmo.

Usage:
    python3 cozmo_autonomy.py --provider strata --use-computer-speaker
    python3 cozmo_autonomy.py --provider ollama --model qwen4:35b-a3b-nvfp4 --vision-model qwen3-vl:8b
    python3 cozmo_autonomy.py --provider strata --no-chat
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time

import pycozmo

from cozmo_mcp.brain import autonomy
from cozmo_mcp.brain import conversation
from cozmo_mcp.robot import pet
from cozmo_mcp.robot import safety
from cozmo_mcp.robot import speech_input
from cozmo_mcp.robot import voice


def _set_led(cli: pycozmo.Client, r: int, g: int, b: int) -> None:
    try:
        light = pycozmo.lights.Light(r, g, b)
        cli.set_backpack_lights_state(light1=light, light2=light, light3=light, light4=light, light5=light)
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Cozmo as an autonomous GrowBot-style creature.")
    parser.add_argument("--interval", type=float, default=6.0, help="Seconds between autonomous ticks (default: 6.0)")
    parser.add_argument("--provider", default=None, help="Brain provider from models.json (strata, ollama, mlx)")
    parser.add_argument("--model", default=None, help="Brain model ID override")
    parser.add_argument("--vision-provider", default=None, help="Vision provider from models.json (ollama, mlx)")
    parser.add_argument("--vision-model", default=None, help="Vision model ID override")
    parser.add_argument("--pet-personality", default="playful", help="Pet pickup personality")
    parser.add_argument("--use-computer-speaker", action="store_true", help="Route Cozmo's voice to computer speaker")
    parser.add_argument("--whisper-model", default="base", help="Whisper model size for mic input (default: base)")
    parser.add_argument("--duration", type=float, default=4.0, help="Mic recording seconds per turn (default: 4.0)")
    parser.add_argument("--handsfree", action="store_true", help="Continuously listen hands-free while Cozmo is autonomous")
    parser.add_argument("--energy-threshold", type=float, default=None, help="Mic RMS threshold for hands-free speech detection (default: auto)")
    parser.add_argument("--silence-timeout", type=float, default=0.9, help="Seconds of silence to end an utterance in hands-free mode")
    parser.add_argument("--web-search", action="store_true", help="Allow Cozmo to search the web for live weather/facts")
    parser.add_argument("--no-chat", action="store_true", help="Run autonomous loop only without interactive prompt")
    args = parser.parse_args()

    if args.use_computer_speaker:
        voice.set_audio_output("computer")
    if args.web_search:
        conversation.set_web_search_enabled(True)
    if args.provider or args.model:
        conversation.configure_llm(provider=args.provider, model=args.model)

    cli = pycozmo.Client()
    cli.start()
    cli.connect()
    cli.wait_for_robot()
    cli.enable_camera(enable=True, color=True)

    safety.attach_cliff_guard(cli)
    pet.attach_pet_behavior(cli)
    pet.pet_controller.configure(personality=args.pet_personality)

    def _on_step(state: dict) -> None:
        dec = state.get("decision") or {}
        action = dec.get("action", "idle")
        mood = dec.get("mood", "neutral")
        thought = dec.get("thought", "")
        obs = state.get("observation", "")
        print(f"\n[auto #{state.get('tick')}] ({mood}) action={action} | saw={obs[:60]} | {thought}")

    status = autonomy.start_autonomy(
        cli,
        interval=args.interval,
        provider=args.provider,
        model=args.model,
        vision_provider=args.vision_provider,
        vision_model=args.vision_model,
        on_step=_on_step,
    )
    print("Cozmo autonomy started:", status)

    running = True
    stop_event = threading.Event()
    sig_count = 0

    def _handle_sig(signum, frame):
        nonlocal running, sig_count
        sig_count += 1
        running = False
        stop_event.set()
        if sig_count == 2:
            raise KeyboardInterrupt
        if sig_count >= 3:
            os._exit(130)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        if args.handsfree:
            print("\nHands-free continuous listening enabled alongside autonomy!")
            print("LED guide: Blue = Listening | Amber = Hearing/Thinking | Green = Speaking")
            print("Just speak naturally anytime — press Ctrl+C to dream and exit.\n")
            listening_announced = False
            while running and not stop_event.is_set():
                if not listening_announced:
                    _set_led(cli, 0, 80, 255)
                    print("[mic] Listening... (speak anytime)")
                    listening_announced = True

                def _on_speech_start() -> None:
                    _set_led(cli, 255, 160, 0)
                    try:
                        cli.set_head_angle(0.35)
                        from cozmo_mcp.robot import emotes

                        emotes.display_expression_on_cozmo(cli, "surprise", duration=1.0, reset_to_neutral=False)
                    except Exception:
                        pass
                    print("[mic] Hearing you...")

                heard = speech_input.listen_for_utterance(
                    model_name=args.whisper_model,
                    energy_threshold=args.energy_threshold,
                    silence_timeout=args.silence_timeout,
                    stop_event=stop_event,
                    on_speech_start=_on_speech_start,
                )
                transcript = (heard.get("text") or "").strip()
                if not transcript:
                    continue
                listening_announced = False
                _set_led(cli, 255, 160, 0)
                print(
                    f"[you] ({heard.get('mic_backend')} / {heard.get('whisper_backend')}, rms={heard.get('rms')}): {transcript!r}"
                )
                if transcript.lower() in ("quit", "exit", "goodbye cozmo"):
                    break
                _set_led(cli, 0, 255, 80)
                print("[cozmo] Thinking & speaking...")
                res = autonomy.interact_with_autonomy(transcript, speak=True, wait_speech=True)
                print(f"[cozmo:{res.get('action')}] {res.get('reply')}\n")
                # Echo-tail cooldown after Cozmo finishes speaking
                stop_event.wait(1.0)
        elif args.no_chat:
            while running and not stop_event.is_set():
                stop_event.wait(1.0)
        else:
            print("\nInteractive chat enabled alongside autonomy!")
            print("Type a message or command (e.g. 'patrol', 'wave', 'look at this', 'status', 'dream', 'quit'),")
            print("or press Enter on a blank line to speak via microphone.\n")
            while running and not stop_event.is_set():
                try:
                    typed = input("[chat / Enter=mic / 'quit'] > ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if typed.lower() in ("quit", "exit", "q"):
                    break
                if typed.lower() == "status":
                    print(autonomy.get_autonomy_status())
                    continue
                if typed.lower() == "dream":
                    print("Dream:", autonomy.trigger_dream(cli))
                    continue

                if typed:
                    transcript = typed
                else:
                    print(f"Listening for {args.duration:.1f}s...")
                    heard = speech_input.listen_and_transcribe(
                        duration=args.duration,
                        model_name=args.whisper_model,
                    )
                    transcript = heard.get("text", "")
                    print(f"You said ({heard.get('mic_backend')} / {heard.get('whisper_backend')}): {transcript!r}")
                    if not transcript:
                        continue

                res = autonomy.interact_with_autonomy(transcript, speak=True)
                print(f"Cozmo [{res.get('action')}]: {res.get('reply')}\n")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        print("\nStopping autonomy and dreaming before sleep...")
        autonomy.stop_autonomy()
        try:
            dream_res = autonomy.trigger_dream(cli)
            print("Dream consolidation:", dream_res)
        except BaseException:
            print("Skipped dream on exit.")
        _set_led(cli, 0, 0, 0)
        pet.detach_pet_behavior()
        safety.detach_cliff_guard()
        try:
            cli.enable_camera(enable=False, color=False)
            cli.stop_all_motors()
            cli.disconnect()
            cli.stop()
        except BaseException:
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
