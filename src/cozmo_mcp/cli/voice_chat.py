"""
Live Mac microphone + Whisper + voice-cloned TTS + Cozmo conversation loop.
Lets you talk naturally to Cozmo:
  - "Patrol the desk"
  - "Look at what I'm holding"
  - "Go to sleep" / "Wake up"
  - "Wave" / "Show HELLO on your screen" / general chat

Usage:
    python3 cozmo_voice_chat.py
    python3 cozmo_voice_chat.py --use-computer-speaker
    python3 cozmo_voice_chat.py --voice-clone-ref /path/to/cozmo_sample.wav
    python3 cozmo_voice_chat.py --whisper-model small --duration 4.5
"""

import argparse
import time
import pycozmo

from cozmo_mcp.brain import conversation
from cozmo_mcp.robot import pet
from cozmo_mcp.robot import safety
from cozmo_mcp.robot import speech_input
from cozmo_mcp.robot import voice


def main() -> None:
    parser = argparse.ArgumentParser(description="Natural voice conversation with Cozmo")
    parser.add_argument(
        "--use-computer-speaker",
        action="store_true",
        help="Route Cozmo's voice to your Mac/computer speaker",
    )
    parser.add_argument(
        "--voice-clone-ref",
        default=None,
        help="Path to a reference WAV file for voice-cloned TTS (XTTS-v2)",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Seconds to record per turn (default: 4.0)",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Spoken language code (default: en)",
    )
    parser.add_argument(
        "--llm-provider",
        default=None,
        help="LLM provider: auto, ollama, openai_compat (LM Studio/llama.cpp), openai, anthropic",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="LLM model name (e.g. llama3.2, qwen2.5:7b)",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        help="Custom LLM base URL (e.g. http://localhost:11434 or http://localhost:1234/v1)",
    )
    parser.add_argument(
        "--web-search",
        action="store_true",
        help="Allow Cozmo to search the web for live weather/facts",
    )
    args = parser.parse_args()

    if args.use_computer_speaker:
        voice.set_audio_output("computer")
    if args.web_search:
        conversation.set_web_search_enabled(True)
    if args.voice_clone_ref:
        voice.set_voice_clone_reference(args.voice_clone_ref)
    if args.llm_provider or args.llm_model or args.llm_url:
        conversation.configure_llm(
            provider=args.llm_provider,
            model=args.llm_model,
            base_url=args.llm_url,
        )

    llm_info = conversation.get_llm_status()
    if llm_info["connected"]:
        print(f"LLM brain: {llm_info['provider']} ({llm_info['model']}) @ {llm_info['base_url']}")
    else:
        print("LLM brain: None detected (start Ollama / LM Studio, or set OPENAI_API_KEY / ANTHROPIC_API_KEY)")

    print("Connecting to Cozmo...")
    with pycozmo.connect() as cli:
        print(f"Connected! Battery: {cli.battery_voltage:.2f}V")
        safety.attach_cliff_guard(cli)
        pet.attach_pet_behavior(cli)
        cli.enable_camera(enable=True, color=True)

        print("\nReady! Press Enter to speak a command, or type a message directly.")
        print("Try saying: 'Patrol the desk', 'Look at what I'm holding', or 'Go to sleep'.")
        print("Type 'quit' or press Ctrl+C to exit.\n")

        try:
            while True:
                typed = input("[Enter = talk on mic, or type text] > ").strip()
                if typed.lower() in ("quit", "exit", "q"):
                    break

                if typed:
                    transcript = typed
                else:
                    print(f"Listening for {args.duration:.1f}s...")
                    heard = speech_input.listen_and_transcribe(
                        duration=args.duration,
                        model_name=args.whisper_model,
                        language=args.language,
                    )
                    transcript = heard["text"]
                    print(f"You said ({heard['whisper_backend']}): {transcript!r}")

                if not transcript:
                    print("(Heard nothing, try again.)")
                    continue

                res = conversation.handle_natural_command(cli, transcript, speak=True)
                print(f"Cozmo [{res.get('action')}]: {res.get('reply')}\n")
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nExiting voice chat...")
        finally:
            pet.detach_pet_behavior()
            safety.detach_cliff_guard()
            cli.enable_camera(enable=False, color=False)
            cli.stop_all_motors()
            print("Disconnected cleanly.")


if __name__ == "__main__":
    main()
