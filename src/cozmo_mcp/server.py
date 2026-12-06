"""
server.py — Generic FastMCP server bootstrap, CLI configuration, and lifecycle.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Optional

# Support Python 3.13+ where stdlib 'chunk' was removed
try:
    import chunk  # noqa: F401
except ImportError:
    try:
        import standard_chunk as chunk  # type: ignore

        sys.modules["chunk"] = chunk
    except ImportError:
        pass

from fastmcp import FastMCP

from cozmo_mcp import cozmo
from cozmo_mcp.brain import conversation
from cozmo_mcp.robot import gestures, pet, safety, voice


mcp = FastMCP("Cozmo Controller")
cozmo.register_tools(mcp)


def configure_from_args(argv: Optional[list] = None) -> None:
    """Parse optional CLI flags for audio, safety, pet mode, gestures, LLM, and web search."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--audio-output", dest="audio_output", default=None)
    parser.add_argument("--use-computer-speaker", action="store_true")
    parser.add_argument("--no-pet-mode", action="store_true")
    parser.add_argument("--pet-personality", default=None)
    parser.add_argument("--no-cliff-protection", action="store_true")
    parser.add_argument("--no-cliff-backup", action="store_true")
    parser.add_argument("--gesture-mode", action="store_true")
    parser.add_argument("--llm-provider", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-url", default=None)
    parser.add_argument("--web-search", action="store_true")
    args, _ = parser.parse_known_args(argv)

    if args.use_computer_speaker:
        voice.set_audio_output("computer")
    elif args.audio_output:
        voice.set_audio_output(args.audio_output)

    if args.no_pet_mode or args.pet_personality:
        pet.pet_controller.configure(
            enabled=False if args.no_pet_mode else None,
            personality=args.pet_personality,
        )
    if args.no_cliff_protection or args.no_cliff_backup:
        safety.cliff_guard.configure(
            enabled=False if args.no_cliff_protection else None,
            auto_backup=False if args.no_cliff_backup else None,
        )
    if args.gesture_mode:
        gestures.gesture_controller.configure(enabled=True)
    if args.llm_provider or args.llm_model or args.llm_url:
        conversation.configure_llm(
            provider=args.llm_provider,
            model=args.llm_model,
            base_url=args.llm_url,
        )
    if args.web_search:
        conversation.set_web_search_enabled(True)


async def cleanup() -> None:
    """Run registered robot cleanup hooks on shutdown."""
    await cozmo.cleanup_cozmo()


def main() -> None:
    """Start the generic FastMCP server."""
    try:
        configure_from_args()
        mcp.run()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        asyncio.run(cleanup())
    finally:
        print("Server stopped.")


if __name__ == "__main__":
    main()
