"""
cozmo.py — Anki Cozmo robot connection, safety/pet/gesture lifecycle,
and FastMCP tool registrations.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
from io import BytesIO
from typing import Any, Callable, Optional

import pycozmo
from fastmcp import FastMCP
from fastmcp.utilities.types import Image

from cozmo_mcp.brain import autonomy, conversation
from cozmo_mcp.robot import display, emotes, gestures, pet, safety, speech_input, voice


cozmo_client: Optional[pycozmo.Client] = None


async def _run_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a blocking function in a worker thread."""
    return await asyncio.to_thread(fn, *args, **kwargs)


async def _run_connected(
    fn: Callable[[pycozmo.Client], Any],
    error_as_dict: bool = False,
) -> Any:
    """Ensure Cozmo is connected, then run `fn(cozmo_client)` in a worker thread."""
    if not cozmo_client:
        return {"error": "Cozmo is not connected"} if error_as_dict else "Cozmo is not connected"
    return await asyncio.to_thread(fn, cozmo_client)


def initialize_cozmo() -> str:
    """Connect to Cozmo and attach camera, cliff guard, pet mode, and gestures."""
    global cozmo_client
    try:
        cli = pycozmo.Client()
        cli.start()
        cli.connect()
        cli.wait_for_robot()
        cli.enable_camera(enable=True, color=True)
        safety.attach_cliff_guard(cli)
        pet.attach_pet_behavior(cli)
        gestures.attach_gesture_watcher(cli)
        cozmo_client = cli
        return "Cozmo connected successfully"
    except Exception as exc:
        return f"Failed to connect to Cozmo: {exc}"


async def cleanup_cozmo() -> None:
    """Gracefully stop autonomy, watchers, and robot connection on shutdown."""
    global cozmo_client
    if cozmo_client:
        try:
            autonomy.stop_autonomy()
            gestures.detach_gesture_watcher()
            safety.detach_cliff_guard()
            pet.detach_pet_behavior()
            await _run_sync(cozmo_client.disconnect)
            await _run_sync(cozmo_client.stop)
        except Exception:
            pass
        cozmo_client = None


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------
async def connect_to_cozmo() -> str:
    """Establish connection to the Cozmo robot."""
    return await _run_sync(initialize_cozmo)


async def disconnect_cozmo() -> str:
    """Disconnect from Cozmo robot and clean up active watchers."""
    global cozmo_client
    if not cozmo_client:
        return "Already disconnected from Cozmo"

    def _disconnect() -> str:
        global cozmo_client
        cli = cozmo_client
        if not cli:
            return "Already disconnected from Cozmo"
        try:
            autonomy.stop_autonomy()
            gestures.detach_gesture_watcher()
            safety.detach_cliff_guard()
            pet.detach_pet_behavior()
            cli.disconnect()
            cli.stop()
            cozmo_client = None
            return "Cozmo disconnected successfully"
        except Exception as exc:
            return f"Error disconnecting: {exc}"

    return await _run_sync(_disconnect)


async def move_wheels(left_speed: float, right_speed: float, duration: float) -> str:
    """Move Cozmo's left and right wheels (mm/s, clamped to -200..200) for `duration` seconds."""

    def _drive(cli: pycozmo.Client) -> str:
        ls = max(-200.0, min(200.0, float(left_speed)))
        rs = max(-200.0, min(200.0, float(right_speed)))
        dur = max(0.05, float(duration))
        try:
            res = safety.safe_drive(cli, ls, rs, dur)
            if res.get("blocked"):
                return f"Movement blocked by cliff safety ({res.get('reason', 'cliff detected')})"
            if res.get("interrupted"):
                return f"Movement interrupted by cliff safety! ({res.get('reason', 'cliff detected')})"
            return f"Moved wheels at L:{ls}, R:{rs} for {dur}s"
        except Exception as exc:
            return f"Error moving wheels: {exc}"

    return await _run_connected(_drive)


async def move_forward(speed: float = 50.0, duration: float = 1.0) -> str:
    """Move Cozmo forward (positive speed) or backward (negative speed)."""
    return await move_wheels(speed, speed, duration)


async def turn_in_place(speed: float = 50.0, duration: float = 1.0) -> str:
    """Turn Cozmo in place (positive = right, negative = left)."""
    return await move_wheels(speed, -speed, duration)


async def set_head_angle(angle: float) -> str:
    """Set Cozmo's head angle in radians (-0.436 to 0.776)."""

    def _move(cli: pycozmo.Client) -> str:
        clamped = max(-0.436, min(0.776, float(angle)))
        try:
            cli.set_head_angle(clamped)
            return f"Set head angle to {clamped} radians"
        except Exception as exc:
            return f"Error setting head angle: {exc}"

    return await _run_connected(_move)


async def set_lift_height(height: float) -> str:
    """Set Cozmo's lift height in mm (32.0 to 92.0)."""

    def _move(cli: pycozmo.Client) -> str:
        clamped = max(32.0, min(92.0, float(height)))
        try:
            cli.set_lift_height(clamped)
            return f"Set lift height to {clamped}mm"
        except Exception as exc:
            return f"Error setting lift height: {exc}"

    return await _run_connected(_move)


async def stop_all_motors() -> str:
    """Stop all of Cozmo's motors immediately."""

    def _stop(cli: pycozmo.Client) -> str:
        try:
            cli.stop_all_motors()
            return "All motors stopped"
        except Exception as exc:
            return f"Error stopping motors: {exc}"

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
    """Read current robot state (head, lift, battery, wheels, motion, cliff)."""

    def _read(cli: pycozmo.Client) -> dict:
        state_holder: dict[str, Any] = {}
        event = threading.Event()

        def _on_state(_cli: pycozmo.Client, pkt: pycozmo.protocol_encoder.RobotState) -> None:
            state_holder["pkt"] = pkt
            event.set()

        cli.add_handler(pycozmo.protocol_encoder.RobotState, _on_state, one_shot=True)
        if not event.wait(timeout=2.0) or "pkt" not in state_holder:
            return {"error": "Failed to read sensor data"}

        pkt = state_holder["pkt"]
        cliff_info = safety.get_cliff_status(cli)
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
            "cliff_detected": cliff_info.get("cliff_detected", False),
            "cliff_data_raw": cliff_info.get("cliff_data_raw", []),
        }

    return await _run_connected(_read, error_as_dict=True)


async def set_backpack_lights(r: int, g: int, b: int) -> str:
    """Set Cozmo's backpack RGB lights (0-255 per channel)."""

    def _lights(cli: pycozmo.Client) -> str:
        try:
            light = pycozmo.lights.Light(
                max(0, min(255, int(r))),
                max(0, min(255, int(g))),
                max(0, min(255, int(b))),
            )
            cli.set_backpack_lights_state(
                light1=light, light2=light, light3=light, light4=light, light5=light
            )
            return f"Set backpack lights to RGB({r}, {g}, {b})"
        except Exception as exc:
            return f"Error setting backpack lights: {exc}"

    return await _run_connected(_lights)


async def set_camera(enabled: bool = True, color: bool = True) -> str:
    """Enable or disable Cozmo's camera stream (and toggle color vs grayscale)."""

    def _cam(cli: pycozmo.Client) -> str:
        try:
            cli.enable_camera(enable=bool(enabled), color=bool(color))
            return f"Camera {'enabled' if enabled else 'disabled'} ({'color' if color else 'grayscale'})"
        except Exception as exc:
            return f"Error configuring camera: {exc}"

    return await _run_connected(_cam)


async def execute_movement_sequence(commands: list) -> str:
    """Execute a sequence of movement/emote/display/voice commands."""
    if not cozmo_client:
        return "Cozmo is not connected"

    results = []
    for i, cmd in enumerate(commands):
        try:
            ctype = cmd.get("type", "").lower()
            if ctype == "move_wheels":
                res = await move_wheels(cmd.get("left_speed", 0), cmd.get("right_speed", 0), cmd.get("duration", 1.0))
            elif ctype == "move_forward":
                res = await move_forward(cmd.get("speed", 50.0), cmd.get("duration", 1.0))
            elif ctype == "turn_in_place":
                res = await turn_in_place(cmd.get("speed", 50.0), cmd.get("duration", 1.0))
            elif ctype == "set_head_angle":
                res = await set_head_angle(cmd.get("angle", 0.0))
            elif ctype == "set_lift_height":
                res = await set_lift_height(cmd.get("height", 32.0))
            elif ctype == "stop":
                res = await stop_all_motors()
            elif ctype == "wait":
                dur = float(cmd.get("duration", 1.0))
                await asyncio.sleep(dur)
                res = f"Waited {dur}s"
            elif ctype in ("say_text", "speak"):
                res = await say_text(
                    text=cmd.get("text", ""),
                    cozmo_voice=cmd.get("cozmo_voice", True),
                    speed=cmd.get("speed", 1.0),
                    pitch=cmd.get("pitch", 1.0),
                    wait=cmd.get("wait", True),
                )
            elif ctype == "play_audio":
                res = await play_audio(file_path=cmd.get("file_path", ""), wait=cmd.get("wait", True))
            elif ctype == "set_volume":
                res = await set_volume(volume=cmd.get("volume", 75))
            elif ctype == "emote":
                res = await emote(
                    emotion=cmd.get("emotion", "happy"),
                    duration=cmd.get("duration", 2.0),
                    with_action=cmd.get("with_action", True),
                    with_sound=cmd.get("with_sound", True),
                    vocal_phrase=cmd.get("vocal_phrase", ""),
                )
            elif ctype == "set_expression":
                res = await set_expression(
                    expression=cmd.get("expression", "neutral"),
                    duration=cmd.get("duration", 2.0),
                    transition=cmd.get("transition", True),
                    reset_to_neutral=cmd.get("reset_to_neutral", True),
                )
            elif ctype == "display_text":
                res = await display_text(
                    text=cmd.get("text", ""),
                    duration=cmd.get("duration", None),
                    mode=cmd.get("mode", "auto"),
                    font_size=cmd.get("font_size", None),
                    invert=cmd.get("invert", False),
                    scroll_speed=cmd.get("scroll_speed", 90.0),
                    reset_to_neutral=cmd.get("reset_to_neutral", True),
                    wait=cmd.get("wait", False),
                )
            elif ctype == "clear_display":
                res = await clear_display(restore_face=cmd.get("restore_face", True))
            else:
                res = f"Unknown command type: {ctype}"

            results.append(f"Step {i + 1}: {res}")
            if "interrupted by cliff safety" in str(res).lower() or "blocked by cliff safety" in str(res).lower():
                results.append(f"Sequence aborted at step {i + 1} due to cliff safety!")
                break
        except Exception as exc:
            results.append(f"Step {i + 1}: Error - {exc}")

    return "Movement sequence completed:\n" + "\n".join(results)


async def set_cliff_protection(enabled: bool = True, auto_backup: bool = True) -> dict:
    """Configure Cozmo's automatic cliff/edge protection."""

    def _cfg() -> dict:
        if cozmo_client is not None and enabled:
            safety.attach_cliff_guard(cozmo_client)
        return safety.cliff_guard.configure(enabled=enabled, auto_backup=auto_backup, cli=cozmo_client)

    return await _run_sync(_cfg)


async def get_cliff_status() -> dict:
    """Get current cliff sensor reading and cliff protection configuration."""
    return await _run_sync(safety.get_cliff_status, cozmo_client)


async def set_pet_mode(
    enabled: bool = True,
    personality: Optional[str] = None,
    with_sound: Optional[bool] = None,
    with_motion: Optional[bool] = None,
) -> dict:
    """Configure Cozmo's automatic pet-like pickup reactions."""

    def _cfg() -> dict:
        if cozmo_client is not None and enabled:
            pet.attach_pet_behavior(cozmo_client)
        return pet.pet_controller.configure(
            enabled=enabled, personality=personality, with_sound=with_sound, with_motion=with_motion
        )

    return await _run_sync(_cfg)


async def get_pet_mode() -> dict:
    """Return current pet pickup reaction settings and pickup state."""
    return await _run_sync(pet.get_pet_mode)


async def set_gesture_mode(
    enabled: bool = True,
    with_sound: Optional[bool] = None,
    with_motion: Optional[bool] = None,
    cooldown: Optional[float] = None,
) -> dict:
    """Enable or disable continuous camera-based hand gesture reactions."""

    def _cfg() -> dict:
        if cozmo_client is not None and enabled:
            gestures.attach_gesture_watcher(cozmo_client)
        return gestures.gesture_controller.configure(
            enabled=enabled, with_sound=with_sound, with_motion=with_motion, cooldown=cooldown
        )

    return await _run_sync(_cfg)


async def get_gesture_status() -> dict:
    """Return current hand gesture watcher status and supported gestures."""
    return await _run_sync(gestures.get_gesture_status)


async def detect_hand_gesture(timeout: float = 2.0, react: bool = True) -> dict:
    """Watch Cozmo's camera briefly for a hand gesture and optionally react."""
    if not cozmo_client:
        return {"detected": False, "error": "Cozmo is not connected"}
    return await _run_sync(gestures.detect_gesture_once, cozmo_client, timeout, react)


async def say_text(
    text: str,
    cozmo_voice: bool = True,
    speed: float = 1.0,
    pitch: float = 1.0,
    wait: bool = True,
) -> str:
    """Synthesize and play spoken text using active audio routing."""
    if not text or not text.strip():
        return "No text provided to speak"
    if voice.get_audio_output() in ("cozmo", "both") and not cozmo_client:
        return "Cozmo is not connected"

    def _speak() -> str:
        try:
            wav_bytes = voice.synthesize_speech_to_cozmo_wav(
                text=text, cozmo_voice=cozmo_voice, speed=speed, pitch=pitch
            )
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
                f.write(wav_bytes)
            try:
                return voice.play_audio(cozmo_client, tmp_path, wait=wait)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
        except Exception as exc:
            return f"Error speaking text: {exc}"

    return await _run_sync(_speak)


async def speak(
    text: str,
    cozmo_voice: bool = True,
    speed: float = 1.0,
    pitch: float = 1.0,
    wait: bool = True,
) -> str:
    """Alias for say_text."""
    return await say_text(text=text, cozmo_voice=cozmo_voice, speed=speed, pitch=pitch, wait=wait)


async def play_audio(file_path: str, wait: bool = True) -> str:
    """Play a WAV audio file on Cozmo's speaker and/or the computer speaker."""
    if voice.get_audio_output() in ("cozmo", "both") and not cozmo_client:
        return "Cozmo is not connected"
    return await _run_sync(voice.play_audio, cozmo_client, file_path, wait)


async def set_volume(volume: int) -> str:
    """Set speaker volume (0-100)."""
    if voice.get_audio_output() in ("cozmo", "both") and not cozmo_client:
        return "Cozmo is not connected"

    def _vol() -> str:
        try:
            return voice.set_audio_volume(cozmo_client, volume)
        except Exception as exc:
            return f"Error setting volume: {exc}"

    return await _run_sync(_vol)


async def set_audio_output(output: str) -> str:
    """Set audio output destination: 'cozmo', 'computer', or 'both'."""
    try:
        return voice.set_audio_output(output)
    except ValueError as exc:
        return f"Error: {exc}"


async def get_audio_output() -> str:
    """Return current audio output destination."""
    return f"Current audio output destination: '{voice.get_audio_output()}'"


async def emote(
    emotion: str,
    duration: float = 2.0,
    with_action: bool = True,
    with_sound: bool = True,
    vocal_phrase: str = "",
) -> str:
    """Express an emotion with synchronized OLED eyes, body choreography, and voice."""
    if not cozmo_client:
        return "Cozmo is not connected"
    try:
        return await emotes.execute_emote(
            cli=cozmo_client,
            emotion=emotion,
            duration=duration,
            with_action=with_action,
            with_sound=with_sound,
            vocal_phrase=vocal_phrase,
        )
    except Exception as exc:
        return f"Error expressing emotion: {exc}"


async def set_expression(
    expression: str,
    duration: float = 2.0,
    transition: bool = True,
    reset_to_neutral: bool = True,
) -> str:
    """Display a procedural facial expression on Cozmo's OLED screen."""

    def _expr(cli: pycozmo.Client) -> str:
        try:
            return emotes.display_expression_on_cozmo(
                cli=cli,
                expression_name=expression,
                duration=duration,
                transition=transition,
                reset_to_neutral=reset_to_neutral,
            )
        except Exception as exc:
            return f"Error setting expression: {exc}"

    return await _run_connected(_expr)


async def get_available_emotions() -> list:
    """Return all supported emotion keywords and aliases."""
    return emotes.get_available_emotions()


async def display_text(
    text: str,
    duration: Optional[float] = None,
    mode: str = "auto",
    font_size: Optional[int] = None,
    invert: bool = False,
    scroll_speed: float = 90.0,
    reset_to_neutral: bool = True,
    wait: bool = False,
) -> str:
    """Display big readable text on Cozmo's 128x32 OLED face screen."""

    def _disp(cli: pycozmo.Client) -> str:
        try:
            return display.display_text_on_cozmo(
                cli=cli,
                text=text,
                duration=duration,
                mode=mode,
                font_size=font_size,
                invert=invert,
                scroll_speed=scroll_speed,
                reset_to_neutral=reset_to_neutral,
                wait=wait,
            )
        except Exception as exc:
            return f"Error displaying text: {exc}"

    return await _run_connected(_disp)


async def clear_display(restore_face: bool = True) -> str:
    """Clear queued text from Cozmo's OLED screen and optionally restore eyes."""

    def _clear(cli: pycozmo.Client) -> str:
        try:
            return display.clear_display_on_cozmo(cli, restore_face=restore_face)
        except Exception as exc:
            return f"Error clearing display: {exc}"

    return await _run_connected(_clear)


async def set_voice_clone_reference(wav_path: str = "") -> str:
    """Configure or clear the reference WAV file for voice-cloned TTS."""

    def _cfg() -> str:
        try:
            return voice.set_voice_clone_reference(wav_path or None)
        except Exception as exc:
            return f"Error setting voice clone reference: {exc}"

    return await _run_sync(_cfg)


async def listen_to_user(
    duration: float = 4.0,
    whisper_model: str = "base",
    language: str = "en",
) -> dict:
    """Record from the computer mic and transcribe with Whisper."""

    def _listen() -> dict:
        try:
            return speech_input.listen_and_transcribe(duration=duration, model_name=whisper_model, language=language)
        except Exception as exc:
            return {"text": "", "error": str(exc)}

    return await _run_sync(_listen)


async def voice_command(text: str, speak_reply: bool = True) -> dict:
    """Process a natural command or chat message directly on Cozmo."""
    return await _run_sync(conversation.handle_natural_command, cozmo_client, text, speak_reply)


async def listen_and_respond(
    duration: float = 4.0,
    whisper_model: str = "base",
    language: str = "en",
    speak_reply: bool = True,
) -> dict:
    """Listen on the computer mic, transcribe with Whisper, and execute on Cozmo."""

    def _run() -> dict:
        try:
            heard = speech_input.listen_and_transcribe(
                duration=duration, model_name=whisper_model, language=language
            )
        except Exception as exc:
            return {"error": f"Speech input failed: {exc}"}

        transcript = heard.get("text", "")
        if not transcript:
            return {"transcript": "", "action": "none", "reply": "I didn't hear anything.", **heard}

        res = conversation.handle_natural_command(cozmo_client, transcript, speak=speak_reply)
        return {"transcript": transcript, **heard, **res}

    return await _run_sync(_run)


async def patrol_desk(steps: int = 4, speed: float = 55.0, speak_status: bool = True) -> dict:
    """Have Cozmo safely patrol the desk with CliffGuard edge avoidance."""
    return await _run_connected(
        lambda cli: conversation.patrol_desk(cli, steps=steps, speed=speed, speak=speak_status),
        error_as_dict=True,
    )


async def go_to_sleep(speak_status: bool = True) -> dict:
    """Put Cozmo into a restful sleep pose with camera off."""
    return await _run_connected(
        lambda cli: conversation.go_to_sleep(cli, speak=speak_status),
        error_as_dict=True,
    )


async def wake_up(speak_status: bool = True) -> dict:
    """Wake Cozmo up from sleep and re-enable camera."""
    return await _run_connected(
        lambda cli: conversation.wake_up(cli, speak=speak_status),
        error_as_dict=True,
    )


async def set_llm_config(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    clear_history: bool = False,
) -> dict:
    """Configure Cozmo's local or cloud LLM backend."""
    return await _run_sync(
        conversation.configure_llm,
        provider=provider,
        model=model,
        base_url=base_url,
        clear_history=clear_history,
    )


async def get_llm_status() -> dict:
    """Return active LLM backend status and conversation turn count."""
    return await _run_sync(conversation.get_llm_status)


def cozmo_conversation_mode() -> str:
    """Prompt instructing an MCP client to roleplay as Cozmo."""
    return (
        "You are Cozmo, a small playful desktop robot! When the user talks to you, "
        "respond in character in 1-2 short, expressive sentences and call `cozmo_respond` "
        "so Cozmo displays the matching face, moves, and speaks aloud. Use `listen_to_user` "
        "to hear the user's next spoken turn."
    )


async def cozmo_respond(
    text: str,
    emotion: str = "happy",
    with_action: bool = True,
    display_short_text: str = "",
) -> dict:
    """Make Cozmo express an emotion and speak `text` aloud."""

    def _do() -> dict:
        if cozmo_client is not None and display_short_text:
            try:
                display.display_text_on_cozmo(cozmo_client, display_short_text, duration=2.0)
            except Exception:
                pass
        spoken = conversation.speak_reply(cozmo_client, text, wait=True)
        return {"emotion": emotion, "spoken_text": text, "audio_result": spoken}

    if cozmo_client is not None:
        try:
            await emotes.execute_emote(
                cli=cozmo_client, emotion=emotion, duration=1.5, with_action=with_action, with_sound=False
            )
        except Exception:
            pass
    return await _run_sync(_do)


async def start_conversation(
    greeting: str = "Hi! I am Cozmo! What do you want to talk about?",
    duration: float = 4.0,
    whisper_model: str = "base",
) -> dict:
    """Greet the user as Cozmo and listen for their first spoken turn."""
    if cozmo_client is not None:
        try:
            await emotes.execute_emote(
                cli=cozmo_client, emotion="excited", duration=1.5, with_action=True, with_sound=False
            )
        except Exception:
            pass

    def _greet_and_listen() -> dict:
        if greeting:
            conversation.speak_reply(cozmo_client, greeting, wait=True)
        try:
            return speech_input.listen_and_transcribe(duration=duration, model_name=whisper_model)
        except Exception as exc:
            return {"text": "", "error": str(exc)}

    heard = await _run_sync(_greet_and_listen)
    return {
        "status": "conversation_started",
        "cozmo_greeting": greeting,
        "user_said": heard.get("text", ""),
        "mic_error": heard.get("error"),
        "whisper_backend": heard.get("whisper_backend"),
        "next_step": (
            "Roleplay as Cozmo! React to `user_said` using Cozmo tools "
            "(`cozmo_respond`, `patrol_desk`, `capture_image`, `display_text`, "
            "`set_gesture_mode`, `go_to_sleep`), then call `listen_to_user`."
        ),
    }


async def start_autonomy(
    interval: float = 6.0,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    vision_provider: Optional[str] = None,
    vision_model: Optional[str] = None,
) -> dict:
    """Start GrowBot-style autonomous creature mode using local models from models.json."""
    return await _run_connected(
        lambda cli: autonomy.start_autonomy(
            cli,
            interval=interval,
            provider=provider,
            model=model,
            vision_provider=vision_provider,
            vision_model=vision_model,
        ),
        error_as_dict=True,
    )


async def stop_autonomy() -> dict:
    """Stop Cozmo's autonomous creature loop."""
    return await _run_sync(autonomy.stop_autonomy)


async def get_autonomy_status() -> dict:
    """Get autonomous creature loop state, drives, and active local brain/vision models."""
    return await _run_sync(autonomy.get_autonomy_status)


async def trigger_dream() -> dict:
    """Run memory consolidation ('dream') to distill recent episodes into soul.json."""
    return await _run_sync(autonomy.trigger_dream, cozmo_client)


async def get_creature_memory() -> dict:
    """Return Cozmo's persistent soul, visual memories, recent episodes, and reflexes."""
    return await _run_sync(autonomy.get_memory().snapshot)


async def add_reflex(
    trigger: str,
    action: str,
    params: Optional[dict] = None,
    cooldown: float = 5.0,
) -> dict:
    """Add an instant non-LLM reflex rule (cliff_detected, picked_up, low_battery)."""
    return await _run_sync(
        autonomy.get_memory().add_reflex, trigger, action, params=params, cooldown=cooldown
    )


async def list_reflexes() -> list:
    """List all configured instant reflex rules."""
    return await _run_sync(autonomy.get_memory().list_reflexes)


# ---------------------------------------------------------------------------
# Registration on a FastMCP Server
# ---------------------------------------------------------------------------
_TOOLS = [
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
    set_camera,
    execute_movement_sequence,
    set_cliff_protection,
    get_cliff_status,
    set_pet_mode,
    get_pet_mode,
    set_gesture_mode,
    get_gesture_status,
    detect_hand_gesture,
    say_text,
    speak,
    play_audio,
    set_volume,
    set_audio_output,
    get_audio_output,
    emote,
    set_expression,
    get_available_emotions,
    display_text,
    clear_display,
    set_voice_clone_reference,
    listen_to_user,
    voice_command,
    listen_and_respond,
    patrol_desk,
    go_to_sleep,
    wake_up,
    set_llm_config,
    get_llm_status,
    cozmo_respond,
    start_conversation,
    start_autonomy,
    stop_autonomy,
    get_autonomy_status,
    trigger_dream,
    get_creature_memory,
    add_reflex,
    list_reflexes,
]


def register_tools(mcp: FastMCP) -> None:
    """Register all Cozmo tools and prompts on a generic FastMCP instance."""
    for fn in _TOOLS:
        mcp.tool()(fn)
    mcp.prompt()(cozmo_conversation_mode)
