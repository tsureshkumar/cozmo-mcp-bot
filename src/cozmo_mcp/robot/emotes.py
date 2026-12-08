"""
Emote and facial expression system for Cozmo robot.
Provides procedural facial expressions (25 distinct expressions),
multimodal emotional choreography (face, body/lift/wheels, and vocal sounds),
and emotion mapping.
"""

import time
import asyncio
from typing import Optional, Dict, Type, List, Tuple
import PIL.Image

import pycozmo
import pycozmo.expressions as exp
import pycozmo.procedural_face as pf

from cozmo_mcp.robot import voice


# Map emotion and mood keywords (lowercase) to pycozmo.expressions classes
EXPRESSION_MAP: Dict[str, Type[pf.ProceduralFace]] = {
    # Happiness / Joy
    "happiness": exp.Happiness,
    "happy": exp.Happiness,
    "joy": exp.Happiness,
    "glad": exp.Happiness,
    "cheerful": exp.Happiness,
    # Excitement
    "excitement": exp.Excitement,
    "excited": exp.Excitement,
    "ecstatic": exp.Excitement,
    # Sadness
    "sadness": exp.Sadness,
    "sad": exp.Sadness,
    "unhappy": exp.Sadness,
    "gloomy": exp.Sadness,
    # Despair / Disappointment
    "despair": exp.Despair,
    "disappointment": exp.Disappointment,
    "disappointed": exp.Disappointment,
    "guilt": exp.Guilt,
    "guilty": exp.Guilt,
    "vulnerability": exp.Vulnerability,
    "rejection": exp.Rejection,
    # Anger / Annoyance
    "anger": exp.Anger,
    "angry": exp.Anger,
    "mad": exp.Anger,
    "annoyance": exp.Annoyance,
    "annoyed": exp.Annoyance,
    "fury": exp.Fury,
    "furious": exp.Fury,
    "disgust": exp.Disgust,
    "disgusted": exp.Disgust,
    # Surprise / Amazement
    "surprise": exp.Surprise,
    "surprised": exp.Surprise,
    "amazement": exp.Amazement,
    "amazed": exp.Amazement,
    "astonished": exp.Amazement,
    # Fear / Horror
    "fear": exp.Fear,
    "afraid": exp.Fear,
    "scared": exp.Fear,
    "horror": exp.Horror,
    "horrified": exp.Horror,
    # Confusion / Skepticism
    "confusion": exp.Confusion,
    "confused": exp.Confusion,
    "puzzled": exp.Confusion,
    "skepticism": exp.Skepticism,
    "skeptical": exp.Skepticism,
    "suspicion": exp.Suspicion,
    "suspicious": exp.Suspicion,
    # Boredom / Tiredness / Sleep
    "boredom": exp.Boredom,
    "bored": exp.Boredom,
    "tiredness": exp.Tiredness,
    "tired": exp.Tiredness,
    "asleep": exp.Asleep,
    "sleepy": exp.Asleep,
    "sleeping": exp.Asleep,
    # Neutral / Social
    "neutral": exp.Neutral,
    "normal": exp.Neutral,
    "idle": exp.Neutral,
    "pleading": exp.Pleading,
    "embarrassment": exp.Embarrassment,
    "embarrassed": exp.Embarrassment,
}

# Default emotional vocalizations when no custom vocal_phrase is provided
EMOTION_SOUNDS = {
    "happy": "Yay!",
    "happiness": "Yay!",
    "excitement": "Whoo-hoo!",
    "excited": "Whoo-hoo!",
    "sad": "Aww...",
    "sadness": "Aww...",
    "disappointment": "Oh no...",
    "despair": "Oh no...",
    "guilt": "Oops...",
    "angry": "Grrr!",
    "anger": "Grrr!",
    "fury": "Hmph!",
    "annoyance": "Ugh!",
    "surprise": "Whoa!",
    "amazement": "Wow!",
    "fear": "Eep!",
    "horror": "Ahhh!",
    "confusion": "Hmm?",
    "skepticism": "Huh?",
    "suspicion": "Hmm...",
    "sleepy": "Zzz...",
    "asleep": "Zzz...",
    "tired": "Yawn...",
    "bored": "Sigh...",
    "pleading": "Please?",
    "embarrassed": "Oops...",
    "neutral": "Beep boop.",
}


def get_available_emotions() -> List[str]:
    """Get list of primary emotion names supported."""
    return sorted(list(set(EXPRESSION_MAP.keys())))


def _overlay_battery_indicator(im_32: PIL.Image.Image, battery_percent: int) -> PIL.Image.Image:
    """Draw a compact battery level icon in the top-right corner of the 128x32 OLED."""
    pct = max(0, min(100, int(battery_percent)))
    out = im_32.copy()
    draw = PIL.ImageDraw.Draw(out)
    fg = 1 if out.mode == "1" else 255
    # Clear a 1px margin behind the icon so it stays legible over facial features
    draw.rectangle([111, 0, 127, 7], fill=0)
    # Battery outline (112..124, 1..6) and positive terminal nub (125..126, 2..5)
    draw.rectangle([112, 1, 124, 6], outline=fg, fill=0)
    draw.rectangle([125, 2, 126, 5], fill=fg)
    # Fill inner bar (max width 9px: x=114..122, y=3..4)
    fill_w = int(round(9 * (pct / 100.0)))
    if pct > 0 and fill_w == 0:
        fill_w = 1
    if fill_w > 0:
        draw.rectangle([114, 3, 113 + fill_w, 4], fill=fg)
    return out


def face_to_display_packet(
    face: pf.ProceduralFace,
    battery_percent: Optional[int] = None,
) -> pycozmo.protocol_encoder.DisplayImage:
    """
    Render a ProceduralFace into a Cozmo 128x32 OLED DisplayImage packet.
    """
    im = face.render()
    # Downsample from 128x64 to Cozmo's 128x32 display resolution
    np_im = pf.np.array(im)
    im_32 = PIL.Image.fromarray(np_im[::2])
    if battery_percent is not None:
        im_32 = _overlay_battery_indicator(im_32, battery_percent)
    encoder = pycozmo.image_encoder.ImageEncoder(im_32)
    buf = bytes(encoder.encode())
    return pycozmo.protocol_encoder.DisplayImage(image=buf)


def generate_face_packets(
    expression_name: str,
    duration: float = 2.0,
    transition: bool = True,
    reset_to_neutral: bool = True,
    battery_percent: Optional[int] = None,
) -> Tuple[List[pycozmo.protocol_encoder.DisplayImage], str]:
    """
    Generate a list of DisplayImage packets animating from neutral face to the target expression,
    holding for the given duration, and optionally transitioning back to neutral.
    
    :param expression_name: Name of emotion/expression
    :param duration: Total duration to show the expression (seconds)
    :param transition: Whether to smoothly interpolate face transitions
    :param reset_to_neutral: Whether to return to neutral face at the end
    :return: (list of DisplayImage packets, canonical expression name)
    """
    key = expression_name.lower().strip()
    face_class = EXPRESSION_MAP.get(key)
    if not face_class:
        available = ", ".join(sorted(list(set(k for k in EXPRESSION_MAP.keys() if len(k) > 3))))
        raise ValueError(f"Unknown expression '{expression_name}'. Available emotions include: {available}")

    target_face = face_class()
    neutral_face = exp.Neutral()

    frame_rate = pycozmo.robot.FRAME_RATE  # 30 fps
    total_frames = max(10, int(round(duration * frame_rate)))

    packets: List[pycozmo.protocol_encoder.DisplayImage] = []

    # Transition from neutral to target (approx 150-200ms = 5-6 frames)
    trans_steps = 6 if transition else 2
    if key != "neutral" and transition:
        for face in pf.interpolate(neutral_face, target_face, steps=trans_steps):
            packets.append(face_to_display_packet(face, battery_percent=battery_percent))

    target_pkt = face_to_display_packet(target_face, battery_percent=battery_percent)

    # Number of frames to hold
    return_steps = (6 if transition else 0) if (reset_to_neutral and key != "neutral") else 0
    hold_frames = max(1, total_frames - len(packets) - return_steps)
    packets.extend([target_pkt] * hold_frames)

    # Return transition back to neutral
    if reset_to_neutral and key != "neutral" and transition:
        for face in pf.interpolate(target_face, neutral_face, steps=return_steps):
            packets.append(face_to_display_packet(face, battery_percent=battery_percent))

    return packets, face_class.__name__


def display_expression_on_cozmo(
    cli: pycozmo.Client,
    expression_name: str,
    duration: float = 2.0,
    transition: bool = True,
    reset_to_neutral: bool = True,
    battery_percent: Optional[int] = None,
) -> str:
    """
    Queue procedural facial expression packets onto Cozmo's animation queue.
    """
    packets, canonical_name = generate_face_packets(
        expression_name=expression_name,
        duration=duration,
        transition=transition,
        reset_to_neutral=reset_to_neutral,
        battery_percent=battery_percent,
    )

    if reset_to_neutral and hasattr(cli, "enable_procedural_face"):
        cli.enable_procedural_face(True)

    with cli.anim_controller.queue.lock:
        cli.anim_controller.queue.image_queue.extend(packets)

    return f"Displaying '{canonical_name}' expression ({len(packets)} frames, ~{duration:.1f}s)"


async def perform_emotional_choreography(
    cli: pycozmo.Client,
    emotion_key: str,
    duration: float = 2.0
) -> None:
    """
    Execute coordinated body, head, and wheel movement matching the emotion.
    Runs asynchronously alongside face animation.
    """
    key = emotion_key.lower().strip()

    def _sync_move():
        try:
            if key in ("happy", "happiness", "joy", "cheerful"):
                # Energetic happy hop, dash forward/back, and symmetric wiggle (ends facing user)
                cli.set_head_angle(0.35)
                cli.set_lift_height(85.0)
                cli.drive_wheels(lwheel_speed=110.0, rwheel_speed=110.0, duration=0.22)
                time.sleep(0.22)
                cli.set_lift_height(32.0)  # "jump" bounce
                time.sleep(0.12)
                cli.set_lift_height(85.0)
                cli.drive_wheels(lwheel_speed=-110.0, rwheel_speed=-110.0, duration=0.22)
                time.sleep(0.22)
                cli.drive_wheels(lwheel_speed=100.0, rwheel_speed=-100.0, duration=0.14)
                time.sleep(0.14)
                cli.drive_wheels(lwheel_speed=-100.0, rwheel_speed=100.0, duration=0.28)
                time.sleep(0.28)
                cli.drive_wheels(lwheel_speed=100.0, rwheel_speed=-100.0, duration=0.14)
                time.sleep(0.14)
                cli.set_lift_height(35.0)
                cli.set_head_angle(0.25)

            elif key in ("excitement", "excited", "ecstatic"):
                # 8-year-old kid hype: double lift-jump, fast forward/back sprint, bouncy wiggle, ends facing user
                cli.set_head_angle(0.5)
                for _ in range(2):
                    cli.set_lift_height(92.0)
                    time.sleep(0.12)
                    cli.set_lift_height(32.0)
                    time.sleep(0.1)
                cli.set_lift_height(90.0)
                cli.drive_wheels(lwheel_speed=140.0, rwheel_speed=140.0, duration=0.24)
                time.sleep(0.24)
                cli.drive_wheels(lwheel_speed=-140.0, rwheel_speed=-140.0, duration=0.24)
                time.sleep(0.24)
                # Symmetric fast wiggle so screen stays facing user
                cli.drive_wheels(lwheel_speed=135.0, rwheel_speed=-135.0, duration=0.18)
                time.sleep(0.18)
                cli.drive_wheels(lwheel_speed=-135.0, rwheel_speed=135.0, duration=0.36)
                time.sleep(0.36)
                cli.drive_wheels(lwheel_speed=135.0, rwheel_speed=-135.0, duration=0.18)
                time.sleep(0.18)
                cli.set_lift_height(35.0)
                cli.set_head_angle(0.28)

            elif key in ("sad", "sadness", "unhappy", "gloomy", "disappointment", "disappointed", "despair", "guilt", "guilty"):
                # Head droops down, lift drops to bottom, slow slight back-step
                cli.set_head_angle(-0.35)
                cli.set_lift_height(32.0)
                time.sleep(0.2)
                cli.drive_wheels(lwheel_speed=-30.0, rwheel_speed=-30.0, duration=0.4)
                time.sleep(max(0.2, duration - 0.8))
                # Return slowly to neutral
                cli.set_head_angle(0.0)

            elif key in ("angry", "anger", "mad", "annoyance", "annoyed", "fury", "furious", "disgust", "disgusted"):
                # Quick jerking movement, wheels twitch, lift snaps up
                cli.set_head_angle(0.2)
                cli.set_lift_height(60.0)
                cli.drive_wheels(lwheel_speed=120.0, rwheel_speed=-120.0, duration=0.12)
                time.sleep(0.12)
                cli.drive_wheels(lwheel_speed=-120.0, rwheel_speed=120.0, duration=0.12)
                time.sleep(0.12)
                cli.drive_wheels(lwheel_speed=100.0, rwheel_speed=100.0, duration=0.1)
                time.sleep(0.1)
                cli.drive_wheels(lwheel_speed=-100.0, rwheel_speed=-100.0, duration=0.1)
                time.sleep(0.1)
                cli.set_head_angle(0.0)
                cli.set_lift_height(35.0)

            elif key in ("surprise", "surprised", "amazement", "amazed", "astonished", "horror", "horrified", "fear", "scared", "afraid"):
                # Head snaps up, lift pops, startled hop back & return facing user
                cli.set_head_angle(0.65)
                cli.set_lift_height(85.0)
                cli.drive_wheels(lwheel_speed=-100.0, rwheel_speed=-100.0, duration=0.18)
                time.sleep(0.2)
                cli.drive_wheels(lwheel_speed=100.0, rwheel_speed=100.0, duration=0.18)
                time.sleep(max(0.2, duration - 0.5))
                cli.set_head_angle(0.25)
                cli.set_lift_height(35.0)

            elif key in ("curious", "confusion", "confused", "puzzled", "skepticism", "skeptical", "suspicion", "suspicious"):
                # Head tilts curiously, quick symmetric peek left/right and return facing user
                cli.set_head_angle(0.35)
                cli.drive_wheels(lwheel_speed=-70.0, rwheel_speed=70.0, duration=0.2)
                time.sleep(0.22)
                cli.drive_wheels(lwheel_speed=70.0, rwheel_speed=-70.0, duration=0.4)
                time.sleep(0.42)
                cli.drive_wheels(lwheel_speed=-70.0, rwheel_speed=70.0, duration=0.2)
                time.sleep(0.2)
                cli.set_head_angle(0.25)

            elif key in ("asleep", "sleepy", "sleeping", "tired", "tiredness", "bored", "boredom"):
                # Slow droop down to ground
                cli.set_head_angle(-0.4)
                cli.set_lift_height(32.0)
                time.sleep(duration)
                cli.set_head_angle(0.0)

            else:
                # Default neutral gentle reset
                cli.set_head_angle(0.0)
                cli.set_lift_height(35.0)
                time.sleep(duration)

        except Exception:
            pass

    await asyncio.to_thread(_sync_move)


async def execute_emote(
    cli: pycozmo.Client,
    emotion: str,
    duration: float = 2.0,
    with_action: bool = True,
    with_sound: bool = True,
    vocal_phrase: Optional[str] = None
) -> str:
    """
    Perform a complete multimodal emote:
    1. Render & display emotional face expression on Cozmo's OLED screen.
    2. Choreograph physical body movement (head, lift, wheels).
    3. Produce vocal sound/speech.
    
    :param cli: Connected PyCozmo client
    :param emotion: Emotion to express (e.g. 'happy', 'sad', 'angry', 'surprised', 'confused')
    :param duration: Duration of emote in seconds (default 2.0)
    :param with_action: Whether to animate head/lift/wheel physical body movements
    :param with_sound: Whether to speak an emotional sound/vocalization
    :param vocal_phrase: Optional custom text to speak instead of default emotion sound
    :return: Status description
    """
    key = emotion.lower().strip()
    if key not in EXPRESSION_MAP:
        available = ", ".join(sorted(list(set(k for k in EXPRESSION_MAP.keys() if len(k) > 3))))
        raise ValueError(f"Unknown emotion '{emotion}'. Choose from: {available}")

    # 1. Queue facial expression frames
    face_msg = display_expression_on_cozmo(
        cli=cli,
        expression_name=key,
        duration=duration,
        transition=True,
        reset_to_neutral=True
    )

    tasks = []

    # 2. Physical motion task
    if with_action:
        tasks.append(perform_emotional_choreography(cli, key, duration=duration))

    # 3. Audio / vocalization task
    if with_sound:
        phrase_to_say = vocal_phrase if vocal_phrase else EMOTION_SOUNDS.get(key, "Beep boop.")
        if phrase_to_say:
            def _speak_sync():
                try:
                    wav_data = voice.synthesize_speech_to_cozmo_wav(
                        text=phrase_to_say,
                        cozmo_voice=True,
                        speed=1.1,
                        pitch=1.2 if key in ("happy", "surprise", "excitement") else 0.9 if key in ("sad", "angry") else 1.0
                    )
                    import tempfile, os
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_f:
                        tmp_path = tmp_f.name
                        tmp_f.write(wav_data)
                    try:
                        voice.play_audio(cli, tmp_path, wait=False)
                    finally:
                        if os.path.exists(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except OSError:
                                pass
                except Exception:
                    pass

            tasks.append(asyncio.to_thread(_speak_sync))

    if tasks:
        await asyncio.gather(*tasks)
    else:
        await asyncio.sleep(duration)

    return f"Emoted '{key}' successfully (face: {face_msg}, action: {with_action}, sound: {with_sound})"
