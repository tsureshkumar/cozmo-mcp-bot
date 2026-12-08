"""
Pet-like pickup/lift reaction system for Cozmo robot.
Listens to PyCozmo's EvtRobotPickedUpChange event and responds like an affectionate,
playful pet using OLED facial expressions, head/lift/tread wiggles, and robotic
vocalizations (automatically routed via voice.play_audio to Cozmo or computer speaker).
"""

import os
import random
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import pycozmo

from cozmo_mcp.robot import emotes
from cozmo_mcp.robot import voice

VALID_PERSONALITIES = ("playful", "cuddly", "shy", "grumpy", "cat")
_TRUTHY_VALUES = {"1", "true", "yes", "on"}
_FALSY_VALUES = {"0", "false", "no", "off"}

# Personality definitions: pickup reactions, held-in-air idle reactions, and put-down reactions
PERSONALITY_PROFILES: Dict[str, Dict[str, Any]] = {
    "playful": {
        "pickup_reactions": [
            ("surprise", "happiness", "Wheee! Up we go!", 1.25),
            ("excitement", "happiness", "Hehe! Hold me!", 1.3),
            ("amazement", "happiness", "Ooh! So high!", 1.2),
            ("happiness", "excitement", "Yip! Yay!", 1.35),
        ],
        "held_reactions": [
            ("happiness", "Hehe, tickles!", 1.25),
            ("pleading", "Purrr...", 1.1),
            ("excitement", "Wheee!", 1.3),
        ],
        "putdown_reactions": [
            ("happiness", "Ta-da! Thanks!", 1.2),
            ("happiness", "Phew! Fun ride!", 1.15),
        ],
        "kick_wheels": True,
    },
    "cuddly": {
        "pickup_reactions": [
            ("happiness", "pleading", "Aww, hugs!", 1.15),
            ("pleading", "happiness", "Purrr... cozy!", 1.05),
            ("happiness", "happiness", "Hehe, I love you!", 1.2),
        ],
        "held_reactions": [
            ("happiness", "Purrr...", 1.05),
            ("asleep", "So cozy...", 0.95),
            ("pleading", "More pets!", 1.15),
        ],
        "putdown_reactions": [
            ("pleading", "Aww, already?", 1.05),
            ("happiness", "Thanks for the hug!", 1.15),
        ],
        "kick_wheels": False,
    },
    "shy": {
        "pickup_reactions": [
            ("fear", "surprise", "Eep! Too high!", 1.35),
            ("surprise", "pleading", "Whoa! Careful!", 1.25),
            ("horror", "pleading", "Eek! Put me down!", 1.3),
        ],
        "held_reactions": [
            ("pleading", "Down please?", 1.15),
            ("fear", "Whoa...", 1.2),
            ("confusion", "Hmm?", 1.15),
        ],
        "putdown_reactions": [
            ("happiness", "Phew! Safe!", 1.15),
            ("surprise", "Back on the floor!", 1.2),
        ],
        "kick_wheels": True,
    },
    "grumpy": {
        "pickup_reactions": [
            ("annoyance", "anger", "Hey! I was busy!", 0.9),
            ("anger", "annoyance", "Hmph! Put me down!", 0.85),
            ("tiredness", "annoyance", "Hey! I was napping!", 0.85),
        ],
        "held_reactions": [
            ("annoyance", "Hmph!", 0.85),
            ("boredom", "Sigh...", 0.85),
            ("skepticism", "Really?", 0.9),
        ],
        "putdown_reactions": [
            ("annoyance", "Finally!", 0.9),
            ("neutral", "Hmph. Better.", 0.95),
        ],
        "kick_wheels": False,
    },
    "cat": {
        "pickup_reactions": [
            ("surprise", "pleading", "Mrrp! Unhand me!", 1.25),
            ("happiness", "excitement", "Meow! Up high!", 1.3),
            ("annoyance", "happiness", "Purrr... okay, fine.", 1.1),
        ],
        "held_reactions": [
            ("happiness", "Purrrrr...", 1.05),
            ("asleep", "Mrrp... cozy...", 1.0),
            ("skepticism", "Meow? Down now?", 1.2),
        ],
        "putdown_reactions": [
            ("happiness", "Mrrp! Back on paws!", 1.2),
            ("neutral", "Hmph. Prowl time.", 1.05),
        ],
        "kick_wheels": True,
    },
}


def normalize_personality(personality: str) -> str:
    """Validate and normalize a pet personality name."""
    if not personality or not isinstance(personality, str):
        raise ValueError(f"Personality must be one of: {', '.join(VALID_PERSONALITIES)}.")
    key = personality.strip().lower()
    if key not in VALID_PERSONALITIES:
        raise ValueError(
            f"Unknown pet personality '{personality}'. Choose from: {', '.join(VALID_PERSONALITIES)}."
        )
    return key


def _default_enabled_from_env() -> bool:
    val = os.environ.get("COZMO_PET_MODE", "").strip().lower()
    if val in _FALSY_VALUES:
        return False
    if val in _TRUTHY_VALUES:
        return True
    return True


def _default_personality_from_env() -> str:
    val = os.environ.get("COZMO_PET_PERSONALITY", "").strip().lower()
    if val in VALID_PERSONALITIES:
        return val
    return "playful"


def _speak_pet_phrase(cli: pycozmo.Client, phrase: str, pitch: float = 1.2) -> None:
    """Synthesize and play a robotic pet vocalization via voice.play_audio (respects audio routing)."""
    if not phrase:
        return
    try:
        wav_data = voice.synthesize_speech_to_cozmo_wav(
            text=phrase,
            cozmo_voice=True,
            speed=1.15,
            pitch=pitch,
        )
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


def _show_pet_face(cli: pycozmo.Client, expression_name: str, duration: float = 1.5, reset_to_neutral: bool = True) -> None:
    """Safely queue a facial expression on Cozmo's OLED."""
    try:
        emotes.display_expression_on_cozmo(
            cli=cli,
            expression_name=expression_name,
            duration=duration,
            transition=True,
            reset_to_neutral=reset_to_neutral,
        )
    except Exception:
        pass


class PetBehaviorController:
    """
    Manages pet-like pickup and put-down reactions on a connected PyCozmo client.
    Non-blocking on PyCozmo's event thread; runs reactions safely in a daemon thread
    with clean cancellation when Cozmo is put down or disconnected.
    """

    def __init__(
        self,
        enabled: Optional[bool] = None,
        personality: Optional[str] = None,
        with_sound: bool = True,
        with_motion: bool = True,
        debounce_sec: float = 0.15,
        held_idle_interval: float = 3.2,
    ):
        self.enabled: bool = _default_enabled_from_env() if enabled is None else bool(enabled)
        self.personality: str = (
            _default_personality_from_env()
            if personality is None
            else normalize_personality(personality)
        )
        self.with_sound: bool = bool(with_sound)
        self.with_motion: bool = bool(with_motion)
        self.debounce_sec: float = max(0.0, float(debounce_sec))
        self.held_idle_interval: float = max(0.2, float(held_idle_interval))

        self._lock = threading.Lock()
        self._cli: Optional[pycozmo.Client] = None
        self._handler: Any = None
        self._is_picked_up: bool = False
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._pickup_count: int = 0

    @property
    def is_attached(self) -> bool:
        with self._lock:
            return self._cli is not None and self._handler is not None

    @property
    def is_picked_up(self) -> bool:
        with self._lock:
            return self._is_picked_up

    @property
    def pickup_count(self) -> int:
        with self._lock:
            return self._pickup_count

    def configure(
        self,
        enabled: Optional[bool] = None,
        personality: Optional[str] = None,
        with_sound: Optional[bool] = None,
        with_motion: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Update pet behavior settings; attaches or detaches listener on active client as needed."""
        with self._lock:
            if personality is not None:
                self.personality = normalize_personality(personality)
            if with_sound is not None:
                self.with_sound = bool(with_sound)
            if with_motion is not None:
                self.with_motion = bool(with_motion)
            if enabled is not None:
                self.enabled = bool(enabled)

            cli = self._cli
            should_be_attached = self.enabled and cli is not None
            currently_attached = self._handler is not None

        if should_be_attached and not currently_attached and cli is not None:
            self.attach(cli)
        elif not should_be_attached and currently_attached:
            self._detach_handler_only()

        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "personality": self.personality,
                "with_sound": self.with_sound,
                "with_motion": self.with_motion,
                "attached": self._cli is not None and self._handler is not None,
                "is_picked_up": self._is_picked_up,
                "pickup_count": self._pickup_count,
            }

    def attach(self, cli: pycozmo.Client) -> None:
        """Bind to a connected PyCozmo client and register EvtRobotPickedUpChange if enabled."""
        with self._lock:
            if self._cli is not None and self._cli is not cli:
                self._detach_locked()
            self._cli = cli
            if self.enabled and self._handler is None:
                self._handler = cli.add_handler(
                    pycozmo.event.EvtRobotPickedUpChange,
                    self._on_picked_up_change,
                )

    def detach(self) -> None:
        """Unregister pickup handler, stop any active reaction, and clear client reference."""
        with self._lock:
            self._detach_locked()
            self._cli = None
            self._is_picked_up = False

    def _detach_handler_only(self) -> None:
        """Unregister pickup handler and stop active reactions while remembering client."""
        with self._lock:
            self._detach_locked()
            self._is_picked_up = False

    def _detach_locked(self) -> None:
        self._stop_event.set()
        if self._cli is not None and self._handler is not None:
            try:
                self._cli.del_handler(pycozmo.event.EvtRobotPickedUpChange, self._handler)
            except Exception:
                pass
            self._handler = None

    def _on_picked_up_change(self, cli: pycozmo.Client, state: bool) -> None:
        """PyCozmo event callback (runs on PyCozmo receiver thread — must stay non-blocking)."""
        picked_up = bool(state)
        with self._lock:
            if not self.enabled:
                return
            was_picked_up = self._is_picked_up
            if picked_up == was_picked_up:
                return
            self._is_picked_up = picked_up
            if picked_up:
                self._pickup_count += 1
            # Interrupt any in-flight reaction loop immediately
            self._stop_event.set()
            new_stop = threading.Event()
            self._stop_event = new_stop
            worker = threading.Thread(
                target=self._run_pickup_sequence if picked_up else self._run_putdown_sequence,
                args=(cli, new_stop),
                daemon=True,
                name="CozmoPetReaction",
            )
            self._worker = worker

        worker.start()

    def _sleep(self, stop_event: threading.Event, seconds: float) -> bool:
        """Interruptible sleep. Returns True if interrupted/cancelled, False if completed normally."""
        if seconds <= 0:
            return stop_event.is_set()
        return stop_event.wait(timeout=seconds)

    def _run_pickup_sequence(self, cli: pycozmo.Client, stop_event: threading.Event) -> None:
        """Perform pet-like pickup reaction and gentle held-in-air idle reactions."""
        # Brief debounce so tiny accelerometer/cliff blips don't trigger false pickups
        if self.debounce_sec > 0 and self._sleep(stop_event, self.debounce_sec):
            return

        with self._lock:
            personality = self.personality
            with_sound = self.with_sound
            with_motion = self.with_motion

        profile = PERSONALITY_PROFILES.get(personality, PERSONALITY_PROFILES["playful"])
        first_expr, second_expr, phrase, pitch = random.choice(profile["pickup_reactions"])
        kick_wheels = profile.get("kick_wheels", True)

        try:
            # Stop existing drive motion first
            if with_motion:
                try:
                    cli.stop_all_motors()
                except Exception:
                    pass

            # 1. Immediate startled/delighted facial expression + pet sound
            _show_pet_face(cli, first_expr, duration=0.8, reset_to_neutral=False)
            if with_sound:
                _speak_pet_phrase(cli, phrase, pitch=pitch)

            # 2. Pet body choreography while lifted
            if with_motion:
                if personality == "grumpy":
                    # Grumpy head tilt & lift thump
                    cli.set_head_angle(0.25)
                    cli.set_lift_height(65.0)
                    if self._sleep(stop_event, 0.25):
                        return
                    cli.set_lift_height(35.0)
                    if self._sleep(stop_event, 0.25):
                        return
                    cli.set_lift_height(60.0)
                elif personality == "cuddly":
                    # Look up affectionately & gentle lift nuzzle
                    cli.set_head_angle(0.55)
                    cli.set_lift_height(55.0)
                    if self._sleep(stop_event, 0.3):
                        return
                    cli.set_lift_height(72.0)
                    if self._sleep(stop_event, 0.35):
                        return
                    cli.set_lift_height(58.0)
                else:
                    # Playful / shy: look up at you, flap lift arms, cute air-pawing treads!
                    cli.set_head_angle(0.6)
                    cli.set_lift_height(82.0)
                    if kick_wheels:
                        cli.drive_wheels(lwheel_speed=110.0, rwheel_speed=-110.0, duration=0.2)
                    if self._sleep(stop_event, 0.22):
                        return
                    cli.set_lift_height(45.0)
                    if kick_wheels:
                        cli.drive_wheels(lwheel_speed=-110.0, rwheel_speed=110.0, duration=0.2)
                    if self._sleep(stop_event, 0.22):
                        return
                    cli.set_lift_height(78.0)
                    if kick_wheels:
                        cli.drive_wheels(lwheel_speed=90.0, rwheel_speed=-90.0, duration=0.18)
                    if self._sleep(stop_event, 0.2):
                        return
                    cli.set_lift_height(55.0)
            else:
                if self._sleep(stop_event, 0.6):
                    return

            # 3. Settle into secondary emotion while held
            if stop_event.is_set():
                return
            _show_pet_face(cli, second_expr, duration=1.8, reset_to_neutral=True)

            # 4. Periodic gentle pet behaviors while user keeps holding Cozmo
            while not self._sleep(stop_event, self.held_idle_interval):
                with self._lock:
                    if not self.enabled or not self._is_picked_up:
                        return
                    cur_profile = PERSONALITY_PROFILES.get(self.personality, PERSONALITY_PROFILES["playful"])
                    cur_sound = self.with_sound
                    cur_motion = self.with_motion

                idle_expr, idle_phrase, idle_pitch = random.choice(cur_profile["held_reactions"])
                _show_pet_face(cli, idle_expr, duration=1.5, reset_to_neutral=True)
                if cur_sound:
                    _speak_pet_phrase(cli, idle_phrase, pitch=idle_pitch)
                if cur_motion:
                    try:
                        cli.set_head_angle(0.45)
                        cli.set_lift_height(68.0)
                        if self._sleep(stop_event, 0.25):
                            return
                        cli.set_lift_height(50.0)
                    except Exception:
                        pass
        except Exception:
            pass

    def _run_putdown_sequence(self, cli: pycozmo.Client, stop_event: threading.Event) -> None:
        """Perform a cute landing / relieved reaction when Cozmo is placed back down."""
        with self._lock:
            personality = self.personality
            with_sound = self.with_sound
            with_motion = self.with_motion

        profile = PERSONALITY_PROFILES.get(personality, PERSONALITY_PROFILES["playful"])
        expr, phrase, pitch = random.choice(profile["putdown_reactions"])

        try:
            if with_motion:
                try:
                    cli.stop_all_motors()
                    cli.set_lift_height(35.0)
                    cli.set_head_angle(0.15)
                except Exception:
                    pass

            _show_pet_face(cli, expr, duration=1.4, reset_to_neutral=True)
            if with_sound:
                _speak_pet_phrase(cli, phrase, pitch=pitch)

            if with_motion:
                if self._sleep(stop_event, 0.4):
                    return
                try:
                    cli.set_head_angle(0.0)
                except Exception:
                    pass
        except Exception:
            pass


# Global singleton pet behavior controller used by server.py
pet_controller = PetBehaviorController()


def attach_pet_behavior(cli: pycozmo.Client) -> None:
    """Attach the global pet pickup controller to a connected PyCozmo client."""
    pet_controller.attach(cli)


def detach_pet_behavior() -> None:
    """Detach the global pet pickup controller and stop any active reaction."""
    pet_controller.detach()
