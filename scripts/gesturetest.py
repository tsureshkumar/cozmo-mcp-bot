"""
Standalone live test program for Cozmo hand gesture recognition.
Connects to Cozmo, enables cliff protection + camera streaming, and reacts live
to your hand gestures in front of Cozmo's camera.

Usage:
    python3 gesturetest.py
    python3 gesturetest.py --use-computer-speaker
    python3 gesturetest.py --use-computer-speaker --cooldown 2.0
"""

import argparse
import time
import pycozmo

from cozmo_mcp.robot import gestures
from cozmo_mcp.robot import safety
from cozmo_mcp.robot import voice


def main() -> None:
    parser = argparse.ArgumentParser(description="Live test for Cozmo hand gestures")
    parser.add_argument(
        "--use-computer-speaker",
        action="store_true",
        help="Route Cozmo's audio reactions to your computer speaker",
    )
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Use grayscale camera stream (lower Wi-Fi/battery; motion gestures work, skin pose needs color)",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=2.0,
        help="Seconds between gesture reactions (default: 2.0)",
    )
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Disable spoken reactions",
    )
    parser.add_argument(
        "--no-motion",
        action="store_true",
        help="Disable body/wheel/lift reactions",
    )
    parser.add_argument(
        "--no-cliff",
        action="store_true",
        help="Disable cliff/edge protection",
    )
    args = parser.parse_args()

    if args.use_computer_speaker:
        voice.set_audio_output("computer")

    print("Connecting to Cozmo...")
    with pycozmo.connect() as cli:
        print(f"Connected! Battery: {cli.battery_voltage:.2f}V")

        # Enable cliff protection (enabled by default)
        safety.cliff_guard.configure(enabled=not args.no_cliff, auto_backup=True)
        safety.attach_cliff_guard(cli)

        # Tilt head slightly up so Cozmo can see your hand clearly
        cli.set_head_angle(0.25)
        cli.enable_camera(enable=True, color=not args.grayscale)

        gestures.gesture_controller.configure(
            enabled=True,
            with_sound=not args.no_sound,
            with_motion=not args.no_motion,
            cooldown_sec=args.cooldown,
        )
        gestures.attach_gesture_watcher(cli)

        print("\nWatching for hand gestures! Try:")
        print("  - Wave side-to-side         -> Happy greeting + lift wave")
        print("  - Swipe left / right        -> Turn left / right")
        print("  - Swipe up / down           -> Raise / lower head & lift")
        if not args.grayscale:
            print("  - Hold open palm (5 fingers)-> Stop + High five!")
            print("  - Hold closed fist          -> Playful fist bump!")
        print("\nPress Ctrl+C to stop.\n")

        last_count = 0
        try:
            while True:
                status = gestures.gesture_controller.get_status()
                if status["gesture_count"] > last_count:
                    last_count = status["gesture_count"]
                    print(
                        f"[{time.strftime('%H:%M:%S')}] Detected gesture #{last_count}: "
                        f"{status['last_gesture']} (battery: {cli.battery_voltage:.2f}V)"
                    )
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nStopping gesture watcher and turning off camera stream...")
        finally:
            gestures.detach_gesture_watcher()
            safety.detach_cliff_guard()
            cli.enable_camera(enable=False, color=False)
            cli.stop_all_motors()
            print("Done!")


if __name__ == "__main__":
    main()
