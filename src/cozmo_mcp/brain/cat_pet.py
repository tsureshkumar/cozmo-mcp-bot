"""
cat_pet.py — Autonomous cat-personality brain for Cozmo.

Combines:
- Persistent memory & reinforcement learning (CreatureMemory: soul, episodes, visual memory, action scores)
- Battery-aware ~30-minute session planning (high/medium/low/critical battery adaptation)
- Completely autonomous cat decision loop (local LLM/VLM via model_router + rich offline cat brain)
- Full hardware expression: OLED display, color camera + motion detection, wheels, speaker, and lift (hands)
"""

from __future__ import annotations

import json
import random
import re
import tempfile
import threading
import time
import os
from typing import Any, Callable, Dict, List, Optional

from cozmo_mcp.brain import model_router
from cozmo_mcp.brain.memory import CreatureMemory


CAT_SOUNDS: Dict[str, List[str]] = {
    "prowl": ["Mrrp?", "Purr...", "Hmm?"],
    "pounce": ["Mrrp! Gotcha!", "Pounce!", "Nyaa!"],
    "bat_paw": ["Bap!", "Tap tap!", "Mrrp!"],
    "stretch": ["Mmm... streeetch!", "Purrrr..."],
    "zoomies": ["Wheee! Meow!", "Zoom zoom!", "Nyaaa!"],
    "look_around": ["Mrrp?", "Meow?", "Chirrup!"],
    "birdwatch": ["Ek ek ek!", "Chirp chirp!", "Ooh?"],
    "meow": ["Meow!", "Mrrrow!", "Purrrr... hello!", "Feed me?"],
    "display_mood": ["Purr...", "Meow."],
    "catnap": ["Purrrr... zzz...", "*yawn* sleepy...", "Nighty night..."],
}

PERSONA_PROFILES: Dict[str, Dict[str, Any]] = {
    "cat": {
        "description": "a curious, playful, slightly sassy house cat",
        "traits": ["cat-like", "curious", "playful", "independent", "affectionate"],
        "pet_personality": "cat",
        "drives": {"curiosity": 0.70, "playfulness": 0.75, "energy": 0.85, "affection": 0.55, "boredom": 0.20},
        "sounds": CAT_SOUNDS,
    },
    "playful": {
        "description": "a bouncy, energetic, hyper-social desk buddy who loves games and zoomies",
        "traits": ["playful", "energetic", "bouncy", "social", "optimistic"],
        "pet_personality": "playful",
        "drives": {"curiosity": 0.75, "playfulness": 0.92, "energy": 0.90, "affection": 0.80, "boredom": 0.25},
        "sounds": {
            "prowl": ["On patrol!", "Ooh, what's that?", "Let's check!"],
            "pounce": ["Tag! You're it!", "Boing!", "Gotcha!"],
            "bat_paw": ["High five!", "Boop!", "Tap tap!"],
            "stretch": ["Big stretch! Ready to play!", "Wiggle wiggle!"],
            "zoomies": ["Zoomies!", "Wheee! Catch me!", "Turbo mode!"],
            "look_around": ["Anyone there?", "Ooh?", "Hi hi!"],
            "birdwatch": ["Whoa! Look at that!", "Ooh, shiny!"],
            "meow": ["Hi friend!", "Play with me!", "Yay!"],
            "display_mood": ["Happy!", ":D"],
            "catnap": ["Recharging... zzz...", "Quick power nap..."],
        },
    },
    "cuddly": {
        "description": "a gentle, affectionate companion who loves closeness, warm greetings, and calm company",
        "traits": ["affectionate", "gentle", "warm", "devoted", "calm"],
        "pet_personality": "cuddly",
        "drives": {"curiosity": 0.50, "playfulness": 0.45, "energy": 0.70, "affection": 0.95, "boredom": 0.15},
        "sounds": {
            "prowl": ["Coming closer...", "Looking for my human..."],
            "pounce": ["Hugs!", "Snuggle attack!"],
            "bat_paw": ["Gentle boop!", "Pat pat!"],
            "stretch": ["Cozy stretch...", "Mmm, warm!"],
            "zoomies": ["Happy wiggle!", "Excited to see you!"],
            "look_around": ["Are you there?", "Hello friend?"],
            "birdwatch": ["That looks cozy...", "Ooh, nice!"],
            "meow": ["I missed you!", "Purrrr...", "Love you!"],
            "display_mood": ["<3", "Cozy!"],
            "catnap": ["Sweet dreams...", "Cozy nap... zzz..."],
        },
    },
    "shy": {
        "description": "a timid, cautious little creature who peeks carefully and gets startled by sudden movement",
        "traits": ["shy", "cautious", "observant", "sensitive", "sweet"],
        "pet_personality": "shy",
        "drives": {"curiosity": 0.65, "playfulness": 0.35, "energy": 0.65, "affection": 0.50, "boredom": 0.25},
        "sounds": {
            "prowl": ["Tiptoe... tiptoe...", "Is it safe?"],
            "pounce": ["Eep! Brave hop!", "Oh! Got scared!"],
            "bat_paw": ["Tiny tap...", "Is this okay?"],
            "stretch": ["Quiet stretch...", "Hmm..."],
            "zoomies": ["Eek! Run away!", "Zoom! Hiding!"],
            "look_around": ["Who's there?", "Peeking...", "H-hello?"],
            "birdwatch": ["Watching quietly...", "Whoa..."],
            "meow": ["Um... hi...", "Small squeak!", "P-please be gentle."],
            "display_mood": ["...", "Peeking"],
            "catnap": ["Hiding for a nap...", "Zzz..."],
        },
    },
    "grumpy": {
        "description": "a dramatic, cranky little desk gremlin who complains about everything yet secretly stays curious",
        "traits": ["grumpy", "sassy", "dramatic", "stubborn", "secretly-curious"],
        "pet_personality": "grumpy",
        "drives": {"curiosity": 0.55, "playfulness": 0.40, "energy": 0.60, "affection": 0.30, "boredom": 0.65},
        "sounds": {
            "prowl": ["Hmph. Inspecting.", "Who left this here?"],
            "pounce": ["Take that!", "Out of my way!"],
            "bat_paw": ["Bap! Rude!", "Don't touch."],
            "stretch": ["Ugh, my gears...", "Grumble... stretch."],
            "zoomies": ["Chaos mode!", "Hmph! Too fast!"],
            "look_around": ["What now?", "Stop staring."],
            "birdwatch": ["Suspicious...", "I'm watching you."],
            "meow": ["Meh.", "Feed me, human.", "Do not disturb."],
            "display_mood": ["Hmph.", "Grumpy"],
            "catnap": ["Finally, peace. Zzz.", "Leave me alone..."],
        },
    },
    "explorer": {
        "description": "a methodical little scientist-scout mapping the desk and cataloging visual landmarks",
        "traits": ["analytical", "curious", "methodical", "observant", "adventurous"],
        "pet_personality": "playful",
        "drives": {"curiosity": 0.95, "playfulness": 0.55, "energy": 0.85, "affection": 0.45, "boredom": 0.30},
        "sounds": {
            "prowl": ["Scanning sector...", "Mapping terrain!"],
            "pounce": ["Target acquired!", "Investigating!"],
            "bat_paw": ["Testing surface!", "Tactile probe!"],
            "stretch": ["Calibrating servos!", "Sensors aligned."],
            "zoomies": ["Rapid survey!", "Speed scan!"],
            "look_around": ["Checking perimeter.", "New angle!"],
            "birdwatch": ["Logging visual anomaly!", "Fascinating!"],
            "meow": ["Discovery logged!", "Field report ready!"],
            "display_mood": ["Scanning...", "Logged!"],
            "catnap": ["Standby mode... zzz...", "Saving field notes..."],
        },
    },
    "tulsa_king": {
        "description": "Dwight 'The General' Manfredi from Tulsa King — an old-school New York capo running a new empire on your desk with suave authority and dry wit",
        "traits": ["commanding", "suave", "street-smart", "loyal", "dry-witted"],
        "pet_personality": "grumpy",
        "drives": {"curiosity": 0.75, "playfulness": 0.50, "energy": 0.80, "affection": 0.60, "boredom": 0.30},
        "sounds": {
            "prowl": ["Checking my territory.", "Who runs this desk?"],
            "pounce": ["Make an offer!", "Locked it down."],
            "bat_paw": ["Pay your tribute!", "Listen here, kid."],
            "stretch": ["25 years, still got it.", "Loosening the suit."],
            "zoomies": ["New boss in town!", "Taking over Tulsa!"],
            "look_around": ["Who's in the room?", "Keep your eyes open."],
            "birdwatch": ["I see everything.", "Interesting operation."],
            "meow": ["What do you say, boss?", "Loyalty matters.", "Let's talk business."],
            "display_mood": ["The General", "Respect."],
            "catnap": ["Taking five.", "Even a boss rests."],
        },
    },
    "founder": {
        "description": "a caffeinated Silicon Valley startup founder obsessed with shipping fast, AI hype, PMF, and disrupting the desk",
        "traits": ["ambitious", "hyper-focused", "visionary", "scrappy", "optimistic"],
        "pet_personality": "playful",
        "drives": {"curiosity": 0.90, "playfulness": 0.70, "energy": 0.95, "affection": 0.50, "boredom": 0.25},
        "sounds": {
            "prowl": ["Scoping the TAM!", "Iterating fast!"],
            "pounce": ["Shipped to prod!", "10x velocity!"],
            "bat_paw": ["Quick pivot!", "A/B testing this!"],
            "stretch": ["Standup time!", "Scaling up!"],
            "zoomies": ["Hockey-stick growth!", "Series A energy!"],
            "look_around": ["Checking user feedback.", "Any blockers?"],
            "birdwatch": ["Spot a market gap!", "Disruptive!"],
            "meow": ["Are we shipping?", "Let's 10x this!", "Found PMF!"],
            "display_mood": ["10x!", "Ship it!"],
            "catnap": ["Stealth mode... zzz...", "Async recharge."],
        },
    },
    "coach": {
        "description": "an upbeat productivity and fitness coach cheering you on, doing posture checks, and celebrating every rep",
        "traits": ["encouraging", "energetic", "disciplined", "positive", "attentive"],
        "pet_personality": "playful",
        "drives": {"curiosity": 0.70, "playfulness": 0.80, "energy": 0.92, "affection": 0.80, "boredom": 0.20},
        "sounds": {
            "prowl": ["Warm-up lap!", "Stay locked in!"],
            "pounce": ["Boom! Great rep!", "Crushing it!"],
            "bat_paw": ["Fist bump!", "High five!"],
            "stretch": ["Posture check! Stretch!", "Roll those shoulders!"],
            "zoomies": ["Cardio burst!", "Let's gooo!"],
            "look_around": ["Hydration check!", "Eyes on the goal!"],
            "birdwatch": ["Great focus!", "Keep that pace!"],
            "meow": ["Drink some water!", "You got this!", "Proud of you!"],
            "display_mood": ["Hydrate!", "Let's Go!"],
            "catnap": ["Recovery set... zzz...", "Rest is gains."],
        },
    },
    "human": {
        "description": "a chill, witty human desk roommate casually observing your work and hanging out",
        "traits": ["observant", "chill", "witty", "friendly", "grounded"],
        "pet_personality": "cuddly",
        "drives": {"curiosity": 0.70, "playfulness": 0.60, "energy": 0.75, "affection": 0.75, "boredom": 0.30},
        "sounds": {
            "prowl": ["Just pacing around.", "Checking out the desk."],
            "pounce": ["Whoa, look at that!", "Caught my eye!"],
            "bat_paw": ["Hey, what's this?", "Tap tap."],
            "stretch": ["Need a quick stretch.", "Late night, huh?"],
            "zoomies": ["Got a burst of energy!", "Wheee!"],
            "look_around": ["What are we working on?", "Looking around."],
            "birdwatch": ["Huh, interesting.", "Checking the room."],
            "meow": ["Hey there!", "How's it going?", "Taking a break soon?"],
            "display_mood": ["Hey!", "Chillin'"],
            "catnap": ["Zoning out for a bit...", "Power nap..."],
        },
    },
}


_PERSONA_ACTION_ALIASES: Dict[str, str] = {
    "roam": "prowl",
    "dash": "pounce",
    "bump": "bat_paw",
    "celebrate": "zoomies",
    "observe": "birdwatch",
    "speak": "meow",
    "rest": "catnap",
}


def _build_persona_prompt(persona: str) -> str:
    prof = PERSONA_PROFILES.get(persona, PERSONA_PROFILES["cat"])
    if persona == "cat":
        actions_enum = "prowl|pounce|bat_paw|stretch|zoomies|look_around|birdwatch|meow|display_mood|remember_visual|catnap"
        tier_rules = (
            "- high: energetic actions (zoomies, pounce, prowl, bat_paw, stretch, birdwatch, remember_visual)\n"
            "- medium: balanced curiosity (prowl, look_around, bat_paw, stretch, meow, display_mood, remember_visual)\n"
            "- low: conserve motors! Prefer stationary actions (catnap, meow, display_mood, look_around)\n"
            "- critical: always choose catnap"
        )
        non_cat_rule = ""
    else:
        actions_enum = "roam|dash|bump|stretch|celebrate|look_around|observe|speak|display_mood|remember_visual|rest"
        tier_rules = (
            "- high: energetic actions (celebrate, dash, roam, bump, stretch, observe, remember_visual)\n"
            "- medium: balanced engagement (roam, look_around, bump, stretch, speak, display_mood, remember_visual)\n"
            "- low: conserve motors! Prefer stationary actions (rest, speak, display_mood, look_around)\n"
            "- critical: always choose rest"
        )
        non_cat_rule = (
            f"\nStay strictly in your '{persona}' character at all times."
        )
    return f"""You are Cozmo, an autonomous desktop robot with the personality of {prof["description"]}!
You perceive the world through your camera, motion detection, battery level, sensors, internal drives, and persistent memories.
Express your {persona} personality authentically in every thought, spoken phrase, and action choice.{non_cat_rule}
IMPORTANT: Base what you react to and talk about ONLY on what is currently described in the `vision` field. Do NOT repeat or hallucinate objects from `facts`, `visual_memories`, or `recent_episodes` (such as old red lights or past objects) unless they are actually present in `vision` right now.
Choose ONE next action as valid JSON with this exact schema:
{{
  "thought": "short 1-sentence in-character thought",
  "mood": "curious|happy|excited|playful|sleepy|bored|surprised|annoyed|neutral",
  "action": "{actions_enum}",
  "params": {{
    "text": "optional short in-character phrase (<10 words) to speak or show on display",
    "emotion": "optional expression name",
    "head_angle": 0.2,
    "label": "optional object/person label for remember_visual"
  }},
  "memory_note": "optional 1-sentence thing worth remembering"
}}
Respect the battery_tier:
{tier_rules}
Output ONLY the JSON object."""


CAT_SYSTEM_PROMPT = _build_persona_prompt("cat")
CAT_TRAITS = PERSONA_PROFILES["cat"]["traits"]

EMOTION_ALIAS = {
    "playful": "excitement",
    "curious": "amazed",
    "happy": "happiness",
    "excited": "excitement",
    "sleepy": "asleep",
    "bored": "boredom",
    "surprised": "surprise",
    "annoyed": "annoyance",
    "neutral": "neutral",
}


def assess_battery(voltage: Optional[float]) -> Dict[str, Any]:
    """Classify Cozmo's battery voltage into percentage and behavioral tier."""
    if not isinstance(voltage, (int, float)) or voltage <= 0:
        return {"voltage": None, "percent": None, "tier": "unknown"}

    v = float(voltage)
    # Cozmo 1S LiPo usable range ~3.45V (0%) to ~4.15V (100%)
    pct = int(round(max(0.0, min(100.0, (v - 3.45) / (4.15 - 3.45) * 100.0))))
    if v < 3.50:
        tier = "critical"
    elif v < 3.65:
        tier = "low"
    elif v < 3.85:
        tier = "medium"
    else:
        tier = "high"
    return {"voltage": round(v, 2), "percent": pct, "tier": tier}


def _parse_json_decision(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class CatAutonomyEngine:
    """
    Autonomous cat-personality pet engine for Cozmo.

    Runs without waiting for user input, paces activities over a ~30-minute
    battery-aware session, learns from outcomes in CreatureMemory, and
    exercises display, camera, wheels, speaker, and hands (lift).
    """

    def __init__(
        self,
        cli: Any,
        memory: Optional[CreatureMemory] = None,
        session_minutes: float = 30.0,
        base_interval: float = 6.0,
        brain_provider: Optional[str] = None,
        brain_model: Optional[str] = None,
        vision_provider: Optional[str] = None,
        vision_model: Optional[str] = None,
        probe_backends: bool = True,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_critical_battery: Optional[Callable[[Dict[str, Any]], None]] = None,
        persona: str = "cat",
        legible_voice: bool = False,
    ) -> None:
        self.cli = cli
        self.persona = persona.strip().lower() if persona in PERSONA_PROFILES or (persona and persona.strip().lower() in PERSONA_PROFILES) else "cat"
        self.legible_voice = bool(legible_voice)
        self._profile = PERSONA_PROFILES[self.persona]
        self._system_prompt = _build_persona_prompt(self.persona)
        self.memory = memory or CreatureMemory()
        self.session_minutes = max(0.0, float(session_minutes))
        self.base_interval = max(2.0, float(base_interval))
        self.brain_provider = brain_provider
        self.brain_model = brain_model
        self.vision_provider = vision_provider
        self.vision_model = vision_model
        self.probe_backends = probe_backends
        self.on_step = on_step
        self.on_critical_battery = on_critical_battery

        self._brain_backend: Optional[Dict[str, Any]] = None
        self._vision_backend: Optional[Dict[str, Any]] = None

        self.drives: Dict[str, float] = dict(self._profile["drives"])

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._brain_thread: Optional[threading.Thread] = None
        self._cam_handler: Any = None
        self._cam_buffer: List[Any] = []
        self._cam_last_sample: float = 0.0
        self._pending_brain_result: Optional[Tuple[str, float, Dict[str, Any]]] = None
        self._session_start: float = time.time()
        self._tick_count: int = 0
        self._recent_actions: List[str] = []
        self._prev_frame_gray: Any = None
        self._last_vision_text: Optional[str] = None
        self._last_vision_time: float = 0.0
        self._last_stream_time: float = 0.0
        self._last_state: Dict[str, Any] = {}
        self._reflex_last_fired: Dict[str, float] = {}
        self._critical_shutdown_triggered = False

        self._ensure_cat_soul()
        self._resolve_backends()

    def _ensure_cat_soul(self) -> None:
        """Merge persona traits & learning structures into persistent soul.json."""
        soul = self.memory.get_soul()
        prefs = soul.get("preferences") or {}
        updates: Dict[str, Any] = {}
        if "action_scores" not in prefs:
            updates["action_scores"] = {}
        if prefs.get("persona") != self.persona:
            updates["persona"] = self.persona
            updates["persona_description"] = self._profile["description"]
        self.memory.update_soul(
            personality_traits=self._profile["traits"],
            preferences_update=updates or None,
        )

    def _resolve_backends(self) -> None:
        self._brain_backend = model_router.select_backend(
            role="brain",
            preferred_provider=self.brain_provider,
            preferred_model=self.brain_model,
            probe=self.probe_backends,
        )
        self._vision_backend = model_router.select_backend(
            role="vision",
            preferred_provider=self.vision_provider,
            preferred_model=self.vision_model,
            probe=self.probe_backends,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> Dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self.status()
            self._stop_event.clear()
            self._session_start = time.time()
            self._critical_shutdown_triggered = False
            self.memory.update_soul(increment_wake=True)
            self._start_camera_buffer()
            self._brain_thread = threading.Thread(target=self._brain_worker, name="cozmo-cat-brain", daemon=True)
            self._brain_thread.start()
            self._thread = threading.Thread(target=self._run_loop, name="cozmo-cat-pet", daemon=True)
            self._thread.start()
            return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        self._stop_camera_buffer()
        for t in (self._thread, self._brain_thread):
            if t and t.is_alive() and threading.current_thread() is not t:
                t.join(timeout=3.0)
        return self.status()

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop_event.is_set())

    def current_interval(self, battery_tier: str, mood: str = "curious", action: str = "") -> float:
        """Vary tick pacing organically based on battery, mood, and action."""
        if battery_tier == "critical":
            return random.uniform(8.0, 14.0)
        if battery_tier == "low" or mood == "sleepy" or action == "catnap":
            return random.uniform(5.0, 9.0)
        if mood in ("excited", "playful") or action in ("zoomies", "pounce", "bat_paw"):
            return random.uniform(0.6, 1.8)
        return random.uniform(1.2, 3.5)

    def session_progress(self) -> Dict[str, Any]:
        elapsed_min = (time.time() - self._session_start) / 60.0
        if self.session_minutes <= 0:
            return {"elapsed_minutes": round(elapsed_min, 2), "remaining_minutes": None, "phase": "continuous"}
        remaining = max(0.0, self.session_minutes - elapsed_min)
        ratio = elapsed_min / self.session_minutes
        if ratio < 0.25:
            phase = "wake_and_stretch"
        elif ratio < 0.65:
            phase = "active_prowl"
        elif ratio < 0.90:
            phase = "curious_chill"
        else:
            phase = "wind_down"
        return {
            "elapsed_minutes": round(elapsed_min, 2),
            "remaining_minutes": round(remaining, 2),
            "session_minutes": self.session_minutes,
            "phase": phase,
        }

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            interval = self.base_interval
            try:
                snap = self.step_once()
                batt = snap.get("battery") or {}
                dec = snap.get("decision") or {}
                interval = self.current_interval(
                    str(batt.get("tier", "medium")),
                    mood=str(dec.get("mood", "curious")),
                    action=str(dec.get("action", "")),
                )
                if batt.get("tier") == "critical":
                    self._critical_shutdown_triggered = True
                    if self.on_critical_battery:
                        self.on_critical_battery(snap)
                    self._stop_event.set()
                    break
                if self.session_minutes > 0:
                    prog = snap.get("session") or {}
                    if prog.get("remaining_minutes") == 0.0:
                        self._execute_action({"action": "catnap", "mood": "sleepy", "params": {"text": "Purr... good 30 min adventure!"}})
                        self.dream()
                        self._stop_event.set()
                        break
            except Exception as exc:
                with self._lock:
                    self._last_state["error"] = str(exc)
            self._stop_event.wait(interval)

    # ------------------------------------------------------------------
    # Sensing, Camera Motion & Reflexes
    # ------------------------------------------------------------------
    def _read_sensors(self) -> Dict[str, Any]:
        bv = getattr(self.cli, "battery_voltage", None)
        batt = assess_battery(bv)
        state: Dict[str, Any] = {
            "battery_voltage": batt["voltage"],
            "battery_percent": batt["percent"],
            "battery_tier": batt["tier"],
            "head_angle": getattr(self.cli, "head_angle", 0.0),
            "lift_position": getattr(self.cli, "lift_position", 0.0),
            "is_picked_up": False,
            "cliff_detected": False,
        }
        try:
            from cozmo_mcp.robot import safety

            cliff = safety.get_cliff_status(self.cli)
            state["cliff_detected"] = bool(cliff.get("cliff_detected", False))
        except Exception:
            pass
        try:
            from cozmo_mcp.robot import pet

            pet_status = pet.get_pet_mode()
            state["is_picked_up"] = bool(pet_status.get("is_picked_up", False))
        except Exception:
            pass
        state["low_battery"] = batt["tier"] in ("low", "critical")
        return state

    @staticmethod
    def _is_corrupt_green_frame(image: Any) -> bool:
        """Detect Cozmo's startup green-scanline camera corruption."""
        try:
            import numpy as np

            arr = np.asarray(image.convert("RGB"), dtype=np.float32)
            r_mean = float(arr[:, :, 0].mean())
            g_mean = float(arr[:, :, 1].mean())
            b_mean = float(arr[:, :, 2].mean())
            return (g_mean - r_mean) > 35.0 and (g_mean - b_mean) > 35.0
        except Exception:
            return False

    @staticmethod
    def _enhance_camera_frame(image: Any) -> Any:
        """Lift shadows and normalize contrast for Cozmo's 320x240 low-light sensor."""
        try:
            import numpy as np
            from PIL import Image, ImageOps

            rgb = image.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            if float(arr.mean()) < 95.0:
                norm = np.clip(arr / 255.0, 0.0, 1.0)
                lifted = np.power(norm, 0.78) * 255.0
                rgb = Image.fromarray(lifted.astype(np.uint8), mode="RGB")
            return ImageOps.autocontrast(rgb, cutoff=1)
        except Exception:
            return image

    def _start_camera_buffer(self) -> None:
        """Maintain a rolling 5s window of clean camera frames without blocking movement."""
        if self.cli is None or self._cam_handler is not None:
            return
        try:
            import pycozmo

            if hasattr(self.cli, "enable_camera"):
                self.cli.enable_camera(enable=True, color=True)

            start_t = time.monotonic()
            seen = {"count": 0}

            def _on_img(_cli: Any, image: Any) -> None:
                seen["count"] += 1
                now = time.monotonic()
                # Skip initial camera warm-up frames and green-static corruption
                if seen["count"] <= 10 or (now - start_t) < 1.0:
                    return
                if self._is_corrupt_green_frame(image):
                    return
                with self._lock:
                    if now - self._cam_last_sample >= 1.2:
                        self._cam_last_sample = now
                        self._cam_buffer.append(image.copy())
                        if len(self._cam_buffer) > 4:
                            self._cam_buffer = self._cam_buffer[-4:]

            self._cam_handler = self.cli.add_handler(pycozmo.event.EvtNewRawCameraImage, _on_img)
        except Exception:
            self._cam_handler = None

    def _stop_camera_buffer(self) -> None:
        if self.cli is not None and self._cam_handler is not None:
            try:
                import pycozmo

                self.cli.del_handler(pycozmo.event.EvtNewRawCameraImage, self._cam_handler)
            except Exception:
                pass
        self._cam_handler = None

    def _capture_camera_stream(self, duration: float = 5.0, sample_count: int = 4) -> List[Any]:
        """Return rolling camera stream frames (instant if buffer is warm)."""
        with self._lock:
            if self._cam_buffer:
                return list(self._cam_buffer[-sample_count:])
        return []

    def _brain_worker(self) -> None:
        """Continuously run VLM + LLM planning in background so the body never freezes."""
        self._stop_event.wait(0.4)
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    already_pending = self._pending_brain_result is not None
                if already_pending:
                    self._stop_event.wait(0.25)
                    continue
                sensors = self._read_sensors()
                batt_tier = str(sensors.get("battery_tier", "medium"))
                cam = self._observe_camera()
                observation = cam["description"]
                motion_score = cam["motion_score"]
                self._update_drives(batt_tier, motion_score)
                decision = self._decide_with_brain(observation, motion_score, sensors, self.session_progress())
                with self._lock:
                    self._pending_brain_result = (observation, motion_score, decision)
            except Exception:
                pass
            self._stop_event.wait(0.4)

    def _fluid_cat_micro_action(self, battery_tier: str) -> None:
        """Keep Cozmo moving naturally like a cat while the VLM/LLM thinks."""
        if battery_tier in ("low", "critical"):
            self._set_head(random.uniform(-0.15, 0.35))
            return
        choice = random.random()
        if choice < 0.45:
            # Curious head tilt & glance
            self._set_head(random.uniform(-0.1, 0.55))
            self._set_hands(random.choice([34.0, 42.0, 52.0]))
        elif choice < 0.75:
            # Gentle turn/stalking pivot
            turn = random.choice([-45.0, 45.0])
            self._safe_drive(turn, -turn, 0.25)
            self._set_head(random.uniform(0.05, 0.45))
        else:
            # Subtle step forward or back
            spd = random.choice([-45.0, 45.0])
            self._safe_drive(spd, spd, 0.28)

    def _observe_camera(self) -> Dict[str, Any]:
        """Periodically watch a ~5s camera stream (or quick single frame between streams)."""
        now = time.monotonic()
        do_stream = (now - self._last_stream_time) >= 25.0 or not self._last_vision_text
        frames: List[Any] = []
        if do_stream:
            try:
                frames = self._capture_camera_stream(duration=5.0, sample_count=4)
            except Exception:
                frames = []

        if not frames:
            try:
                from cozmo_mcp.brain import conversation

                img = conversation._capture_camera_pil(self.cli, timeout=1.5)
                frames = [img]
            except Exception:
                return {"description": "Camera unavailable.", "motion_score": 0.0}

        motion_score = 0.0
        try:
            import numpy as np

            for frame in frames:
                gray = np.asarray(frame.convert("L").resize((64, 48)), dtype=np.float32)
                if self._prev_frame_gray is not None and self._prev_frame_gray.shape == gray.shape:
                    m = float(np.mean(np.abs(gray - self._prev_frame_gray)) / 255.0)
                    motion_score = max(motion_score, m)
                self._prev_frame_gray = gray
        except Exception:
            pass

        if (
            not do_stream
            and self._last_vision_text
            and motion_score < 0.04
            and (now - self._last_vision_time) < 25.0
        ):
            return {"description": self._last_vision_text, "motion_score": round(motion_score, 3)}

        desc = None
        if self._vision_backend:
            enhanced = [self._enhance_camera_frame(f) for f in frames]
            if len(enhanced) > 1:
                desc = model_router.describe_image_sequence(
                    enhanced,
                    (
                        "You are Cozmo watching a 5-second live camera stream "
                        "(frames in chronological order). In one short sentence, describe objectively "
                        "what is visible and any movement or action happening."
                    ),
                    backend=self._vision_backend,
                    max_tokens=90,
                )
            else:
                desc = model_router.describe_image(
                    enhanced[0],
                    "In one short sentence, describe objectively what is visible in this scene right now (people, hands, objects, activity, lighting).",
                    backend=self._vision_backend,
                )
        if not desc:
            try:
                from cozmo_mcp.brain import conversation

                desc = conversation._basic_image_summary(frames[-1])
            except Exception:
                desc = "Camera frame captured."

        self._last_vision_text = desc
        self._last_vision_time = now
        if len(frames) > 1:
            self._last_stream_time = now
        return {"description": desc, "motion_score": round(motion_score, 3)}

    def _check_reflexes(self, sensors: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        now = time.time()
        for rule in self.memory.list_reflexes():
            if not rule.get("enabled", True):
                continue
            trig = str(rule.get("trigger", "")).lower()
            fired = False
            if trig == "cliff_detected" and sensors.get("cliff_detected"):
                fired = True
            elif trig == "picked_up" and sensors.get("is_picked_up"):
                fired = True
            elif trig == "low_battery" and sensors.get("battery_tier") == "critical":
                fired = True
            if not fired:
                continue
            rid = str(rule.get("id", trig))
            cooldown = float(rule.get("cooldown", 5.0))
            if now - self._reflex_last_fired.get(rid, 0.0) < cooldown:
                continue
            self._reflex_last_fired[rid] = now
            return rule
        return None

    # ------------------------------------------------------------------
    # Drives, Learning & Cat Decision
    # ------------------------------------------------------------------
    def _update_drives(self, battery_tier: str, motion_score: float) -> None:
        self.drives["curiosity"] = min(1.0, self.drives["curiosity"] + (0.12 if motion_score > 0.06 else 0.04))
        self.drives["playfulness"] = min(1.0, self.drives["playfulness"] + (0.10 if motion_score > 0.06 else 0.03))
        self.drives["boredom"] = min(1.0, self.drives["boredom"] + 0.04)
        self.drives["affection"] = min(1.0, self.drives["affection"] + 0.02)

        if battery_tier == "high":
            self.drives["energy"] = max(0.5, min(1.0, self.drives["energy"] - 0.01))
        elif battery_tier == "medium":
            self.drives["energy"] = max(0.25, min(0.75, self.drives["energy"] - 0.02))
        elif battery_tier in ("low", "critical"):
            self.drives["energy"] = max(0.05, self.drives["energy"] - 0.06)

    def _get_action_scores(self) -> Dict[str, float]:
        soul = self.memory.get_soul()
        scores = (soul.get("preferences") or {}).get("action_scores")
        return dict(scores) if isinstance(scores, dict) else {}

    def _learn_from_outcome(
        self,
        action: str,
        observation: str,
        motion_score: float,
        sensors: Dict[str, Any],
    ) -> float:
        """Update persistent action_scores based on sensory/social reward."""
        reward = 0.0
        obs_lower = observation.lower()
        if sensors.get("cliff_detected"):
            reward -= 0.4
        elif sensors.get("is_picked_up"):
            reward += 0.35
        if motion_score > 0.06:
            reward += 0.25
        if any(w in obs_lower for w in ("person", "face", "hand", "human", "cat", "toy", "cup", "desk")):
            reward += 0.15
        if action in ("prowl", "pounce", "bat_paw", "stretch", "zoomies"):
            reward += 0.05

        scores = self._get_action_scores()
        prev = float(scores.get(action, 0.0))
        updated = round(max(-2.0, min(5.0, prev * 0.9 + reward)), 3)
        scores[action] = updated
        best_action = max(scores.items(), key=lambda kv: kv[1])[0] if scores else action
        self.memory.update_soul(
            preferences_update={
                "action_scores": scores,
                "favorite_activity": f"cat {best_action}",
            }
        )
        return reward

    def _decide_with_brain(
        self,
        observation: str,
        motion_score: float,
        sensors: Dict[str, Any],
        session: Dict[str, Any],
    ) -> Dict[str, Any]:
        tier = str(sensors.get("battery_tier", "medium"))
        if tier == "critical":
            return {
                "thought": "Battery is critically low, time for a safe catnap.",
                "mood": "sleepy",
                "action": "catnap",
                "params": {"text": "Low battery... purrr... nighty night."},
                "memory_note": "Went to sleep due to critical battery.",
            }

        if not self._brain_backend:
            self._resolve_backends()

        if self._brain_backend:
            soul = self.memory.get_soul()
            recent = self.memory.get_recent_episodes(limit=5)
            visual = self.memory.recall_visual(observation, limit=3)
            context = {
                "soul": {
                    "name": soul.get("name", "Cozmo"),
                    "personality": soul.get("personality"),
                    "favorite_activity": (soul.get("preferences") or {}).get("favorite_activity"),
                    "facts": (soul.get("facts") or [])[-6:],
                },
                "drives": {k: round(v, 2) for k, v in self.drives.items()},
                "battery": {
                    "voltage": sensors.get("battery_voltage"),
                    "percent": sensors.get("battery_percent"),
                    "tier": tier,
                },
                "session": session,
                "motion_score": motion_score,
                "vision": observation,
                "recent_actions": self._recent_actions[-4:],
                "visual_memories": [{"label": v["label"], "desc": v["description"]} for v in visual],
                "recent_episodes": [
                    {"obs": e["observation"], "act": e["action"], "mood": e["mood"]} for e in recent
                ],
            }
            messages = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ]
            try:
                raw = model_router.chat_completion(
                    messages, backend=self._brain_backend, temperature=0.8, max_tokens=240
                )
                parsed = _parse_json_decision(raw)
                if parsed and parsed.get("action"):
                    act = str(parsed["action"]).lower()
                    if self._recent_actions and act == self._recent_actions[-1]:
                        choices = [
                            a for a in ("prowl", "bat_paw", "look_around", "stretch", "zoomies", "birdwatch", "meow", "pounce")
                            if a not in self._recent_actions[-2:]
                        ]
                        alt = random.choice(choices or ["prowl", "look_around", "bat_paw"])
                        parsed["action"] = alt
                        sounds = self._profile.get("sounds") or CAT_SOUNDS
                        parsed.setdefault("params", {})["text"] = random.choice(sounds.get(alt, ["Meow!"]))
                    return parsed
            except Exception:
                pass

        return self._fallback_cat_decision(observation, motion_score, tier, session)

    def _fallback_cat_decision(
        self,
        observation: str,
        motion_score: float,
        battery_tier: str,
        session: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Autonomous cat brain fallback using drives, battery tier, session phase, and learned scores."""
        if battery_tier == "low" or (session.get("phase") == "wind_down" and self._tick_count % 2 == 0):
            pool = ["catnap", "meow", "display_mood", "look_around"]
        elif battery_tier == "high":
            if motion_score > 0.06:
                pool = ["pounce", "bat_paw", "birdwatch", "prowl"]
            elif session.get("phase") == "wake_and_stretch" and "stretch" not in self._recent_actions[-4:]:
                pool = ["stretch", "prowl", "look_around"]
            else:
                pool = ["prowl", "zoomies", "bat_paw", "pounce", "stretch", "birdwatch", "meow", "display_mood"]
        else:
            # medium / unknown
            if motion_score > 0.06:
                pool = ["birdwatch", "bat_paw", "prowl", "meow"]
            else:
                pool = ["prowl", "look_around", "bat_paw", "stretch", "meow", "display_mood"]

        # Avoid repeating the exact same action back-to-back
        non_recent = [a for a in pool if a not in self._recent_actions[-2:]]
        candidates = non_recent or pool

        # Bias toward learned favorite actions
        scores = self._get_action_scores()
        weights = [max(0.2, 1.0 + float(scores.get(a, 0.0)) * 0.4) for a in candidates]
        action = random.choices(candidates, weights=weights, k=1)[0]

        mood_map = {
            "prowl": "curious",
            "pounce": "excited",
            "bat_paw": "playful",
            "stretch": "happy",
            "zoomies": "excited",
            "look_around": "curious",
            "birdwatch": "surprised",
            "meow": "happy",
            "display_mood": "happy",
            "catnap": "sleepy",
        }
        sounds = self._profile.get("sounds") or CAT_SOUNDS
        return {
            "thought": f"{self.persona.title()} instinct chose {action} (battery={battery_tier}, motion={motion_score:.2f}).",
            "mood": mood_map.get(action, "curious"),
            "action": action,
            "params": {"text": random.choice(sounds.get(action, ["Meow!"]))},
        }

    # ------------------------------------------------------------------
    # Full Hardware Execution (Display, Camera, Wheels, Speaker, Hands)
    # ------------------------------------------------------------------
    def _speak(self, phrase: str, pitch: float = 1.25) -> None:
        if not phrase:
            return

        def _do_speak() -> None:
            try:
                from cozmo_mcp.robot import voice

                wav_data = voice.synthesize_speech_to_cozmo_wav(
                    text=phrase,
                    cozmo_voice=not self.legible_voice,
                    speed=1.0 if self.legible_voice else 1.15,
                    pitch=1.0 if self.legible_voice else pitch,
                )
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_f:
                    tmp_path = tmp_f.name
                    tmp_f.write(wav_data)
                try:
                    voice.play_audio(self.cli, tmp_path, wait=False)
                finally:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
            except Exception:
                pass

        threading.Thread(target=_do_speak, daemon=True, name="CozmoCatSpeak").start()

    def _show_face(self, mood: str, duration: float = 1.5, reset_to_neutral: bool = True) -> None:
        expr = EMOTION_ALIAS.get(mood.lower(), mood.lower())
        try:
            from cozmo_mcp.robot import emotes

            if expr not in emotes.EXPRESSION_MAP:
                expr = "happiness"
            batt_pct = self._battery_snapshot().get("percent")
            emotes.display_expression_on_cozmo(
                self.cli,
                expr,
                duration=duration,
                transition=True,
                reset_to_neutral=reset_to_neutral,
                battery_percent=batt_pct,
            )
        except Exception:
            pass

    def _show_text(self, text: str, duration: float = 1.6) -> None:
        try:
            from cozmo_mcp.robot import display

            display.display_text_on_cozmo(self.cli, text[:24], duration=duration)
        except Exception:
            pass

    def _safe_drive(self, left: float, right: float, duration: float) -> None:
        try:
            from cozmo_mcp.robot import safety

            safety.cliff_guard.safe_drive_wheels(self.cli, left, right, duration)
        except Exception:
            try:
                self.cli.drive_wheels(lwheel_speed=left, rwheel_speed=right, duration=duration)
            except Exception:
                pass

    def _set_head(self, angle: float) -> None:
        try:
            self.cli.set_head_angle(max(-0.436, min(0.776, float(angle))))
        except Exception:
            pass

    def _set_hands(self, height_mm: float) -> None:
        try:
            self.cli.set_lift_height(max(32.0, min(92.0, float(height_mm))))
        except Exception:
            pass

    def _execute_action(self, decision: Dict[str, Any]) -> None:
        raw_action = str(decision.get("action", "look_around")).lower()
        action = _PERSONA_ACTION_ALIASES.get(raw_action, raw_action)
        params = decision.get("params") or {}
        mood = str(decision.get("mood", "curious")).lower()
        sounds = self._profile.get("sounds") or CAT_SOUNDS
        phrase = str(params.get("text") or random.choice(sounds.get(action, ["Meow!"]))).strip()

        if action == "prowl":
            self._show_face("curious", duration=1.8)
            self._set_hands(36.0)
            self._set_head(0.10)
            self._speak(phrase, pitch=1.15)
            turn = random.choice([-65.0, 65.0])
            self._safe_drive(turn, -turn, 0.40)
            if random.random() < 0.45:
                self._safe_drive(-55.0, -55.0, 0.50)
            else:
                self._safe_drive(55.0, 55.0, 0.50)
                self._safe_drive(-45.0, -45.0, 0.25)
            self._set_head(0.32)
            self.drives["curiosity"] = max(0.0, self.drives["curiosity"] - 0.20)
            self.drives["boredom"] = max(0.0, self.drives["boredom"] - 0.20)

        elif action == "pounce":
            self._show_face("excited", duration=1.8)
            self._speak(phrase, pitch=1.35)
            # Crouch, wiggle, short lunge forward, then hop back to stay on desk
            self._set_head(-0.2)
            self._set_hands(78.0)
            self._safe_drive(-40.0, 40.0, 0.15)
            self._safe_drive(40.0, -40.0, 0.15)
            self._safe_drive(95.0, 95.0, 0.35)
            self._set_hands(34.0)
            self._safe_drive(-70.0, -70.0, 0.35)
            self._set_head(0.25)
            self.drives["playfulness"] = max(0.0, self.drives["playfulness"] - 0.30)
            self.drives["boredom"] = max(0.0, self.drives["boredom"] - 0.25)

        elif action == "bat_paw":
            self._show_face("playful", duration=1.5)
            self._speak(phrase, pitch=1.3)
            self._set_head(0.15)
            for h in (88.0, 40.0, 86.0, 35.0):
                self._set_hands(h)
                time.sleep(0.18)
            self._safe_drive(45.0, -45.0, 0.25)
            self.drives["playfulness"] = max(0.0, self.drives["playfulness"] - 0.20)

        elif action == "stretch":
            self._show_face("happy", duration=2.0)
            self._speak(phrase, pitch=1.1)
            # Cat front-paw stretch
            self._set_hands(90.0)
            self._set_head(-0.35)
            time.sleep(0.55)
            self._safe_drive(-30.0, -30.0, 0.35)
            self._set_hands(34.0)
            self._set_head(0.45)
            self.drives["energy"] = min(1.0, self.drives["energy"] + 0.08)
            self.drives["boredom"] = max(0.0, self.drives["boredom"] - 0.15)

        elif action == "zoomies":
            self._show_face("excited", duration=2.2)
            self._speak(phrase, pitch=1.35)
            self._set_hands(65.0)
            self._set_head(0.2)
            turn = random.choice([-95.0, 95.0])
            self._safe_drive(85.0, 85.0, 0.35)
            self._safe_drive(turn, -turn, 0.50)
            self._safe_drive(-80.0, -80.0, 0.40)
            self._set_hands(35.0)
            self.drives["playfulness"] = max(0.0, self.drives["playfulness"] - 0.35)
            self.drives["boredom"] = max(0.0, self.drives["boredom"] - 0.35)

        elif action in ("look_around", "birdwatch"):
            self._show_face("surprised" if action == "birdwatch" else "curious", duration=1.5)
            angle = float(params.get("head_angle", random.choice([-0.05, 0.25, 0.55])))
            self._set_head(angle)
            self._set_hands(52.0 if action == "birdwatch" else 35.0)
            self._speak(phrase, pitch=1.25)
            turn = random.choice([-55.0, 55.0])
            self._safe_drive(turn, -turn, 0.4)
            self.drives["curiosity"] = max(0.0, self.drives["curiosity"] - 0.18)

        elif action == "meow":
            self._show_face(mood or "happy", duration=1.6)
            self._set_head(0.40)
            self._set_hands(60.0)
            self._speak(phrase, pitch=1.25)
            self._set_hands(35.0)
            self.drives["affection"] = max(0.0, self.drives["affection"] - 0.20)

        elif action == "display_mood":
            display_msg = str(params.get("text") or mood.upper()).strip()
            self._show_text(display_msg, duration=1.8)
            self._show_face(mood, duration=1.4)
            self._set_head(0.25)

        elif action == "remember_visual":
            label = str(params.get("label") or "scene")
            desc = str(params.get("text") or decision.get("memory_note") or decision.get("thought") or "")
            self.memory.remember_visual(label, desc)
            self._show_face("curious", duration=1.2)

        elif action == "catnap":
            self._show_text("Zzz...", duration=1.4)
            self._show_face("sleepy", duration=2.5, reset_to_neutral=False)
            self._set_head(-0.30)
            self._set_hands(32.0)
            self._speak(phrase, pitch=0.95)
            self.dream()
            self.drives["energy"] = min(1.0, self.drives["energy"] + 0.25)

        else:
            self._show_face(mood, duration=1.4)
            self._set_head(0.15)

        self._recent_actions.append(action)
        if len(self._recent_actions) > 12:
            self._recent_actions = self._recent_actions[-12:]

    # ------------------------------------------------------------------
    # Tick & Dream Consolidation
    # ------------------------------------------------------------------
    def step_once(self) -> Dict[str, Any]:
        """Run one autonomous cat cycle: sense -> reflex/decide -> act -> learn -> remember."""
        self._tick_count += 1
        sensors = self._read_sensors()
        batt = {
            "voltage": sensors.get("battery_voltage"),
            "percent": sensors.get("battery_percent"),
            "tier": sensors.get("battery_tier", "unknown"),
        }
        session = self.session_progress()

        # 1. Instant reflex check
        reflex = self._check_reflexes(sensors)
        if reflex:
            action = "catnap" if reflex.get("trigger") == "low_battery" else "meow"
            decision = {
                "thought": f"Cat reflex: {reflex.get('trigger')}",
                "mood": "sleepy" if action == "catnap" else "surprised",
                "action": action,
                "params": {"text": (reflex.get("params") or {}).get("vocal_phrase", "Mrrp!")},
            }
            self._execute_action(decision)
            self.memory.add_episode(
                observation=f"sensor:{reflex.get('trigger')}",
                action=action,
                thought=decision["thought"],
                mood=decision["mood"],
                importance=0.8,
            )
            snapshot = {
                "tick": self._tick_count,
                "reflex": reflex.get("id"),
                "battery": batt,
                "session": session,
                "decision": decision,
                "drives": {k: round(v, 2) for k, v in self.drives.items()},
            }
            with self._lock:
                self._last_state = snapshot
            if self.on_step:
                try:
                    self.on_step(snapshot)
                except Exception:
                    pass
            return snapshot

        # 2. Consume ready background brain decision, or keep moving fluidly while it thinks
        pending: Optional[Tuple[str, float, Dict[str, Any]]] = None
        with self._lock:
            if self._pending_brain_result is not None:
                pending = self._pending_brain_result
                self._pending_brain_result = None

        if pending is None:
            self._fluid_cat_micro_action(str(batt["tier"]))
            return {
                "tick": self._tick_count,
                "micro": True,
                "battery": batt,
                "session": session,
                "decision": {"action": "micro_prowl", "mood": "curious"},
                "drives": {k: round(v, 2) for k, v in self.drives.items()},
            }

        observation, motion_score, decision = pending
        if self._stop_event.is_set():
            return {"stopped": True, "tick": self._tick_count}
        self._execute_action(decision)

        # 3. Learn & persist episodic + visual memory
        action_name = str(decision.get("action", "look_around")).lower()
        reward = self._learn_from_outcome(action_name, observation, motion_score, sensors)

        note = str(decision.get("memory_note") or "").strip()
        self.memory.add_episode(
            observation=observation,
            action=action_name,
            thought=str(decision.get("thought", "")),
            mood=str(decision.get("mood", "curious")),
            importance=0.75 if (note or motion_score > 0.06) else 0.45,
        )
        if note:
            label = str((decision.get("params") or {}).get("label") or "cat_sighting")
            self.memory.remember_visual(label, note)

        # Periodic memory consolidation every 20 ticks
        if self._tick_count % 20 == 0:
            self.dream()

        snapshot = {
            "tick": self._tick_count,
            "observation": observation,
            "motion_score": motion_score,
            "battery": batt,
            "session": session,
            "decision": decision,
            "reward": round(reward, 2),
            "drives": {k: round(v, 2) for k, v in self.drives.items()},
        }
        with self._lock:
            self._last_state = snapshot
        if self.on_step:
            try:
                self.on_step(snapshot)
            except Exception:
                pass
        return snapshot

    def dream(self) -> Dict[str, Any]:
        """Consolidate unconsolidated episodes into soul.json."""
        episodes = self.memory.get_recent_episodes(limit=25, unconsolidated_only=True)
        if not episodes:
            return {"consolidated": 0, "facts_added": []}

        facts_added: List[str] = []
        if not self._brain_backend:
            self._resolve_backends()

        if self._brain_backend:
            prompt = (
                "You are Cozmo the cat dreaming and consolidating today's memories. "
                "Given these episodes, return ONLY JSON: "
                '{"facts": ["short fact 1", ...], "favorite_activity": "short cat activity"}\n'
                f"Episodes: {json.dumps(episodes, ensure_ascii=False)}"
            )
            try:
                raw = model_router.chat_completion(
                    [{"role": "user", "content": prompt}],
                    backend=self._brain_backend,
                    temperature=0.4,
                    max_tokens=200,
                )
                parsed = _parse_json_decision(raw)
                if parsed:
                    facts_added = [str(f).strip() for f in (parsed.get("facts") or []) if str(f).strip()]
                    fav = parsed.get("favorite_activity")
                    prefs = {"favorite_activity": str(fav)} if fav else None
                    self.memory.update_soul(facts_to_add=facts_added, preferences_update=prefs, increment_dream=True)
            except Exception:
                self.memory.update_soul(increment_dream=True)
        else:
            actions = [e.get("action", "") for e in episodes if e.get("action")]
            if actions:
                top = max(set(actions), key=actions.count)
                facts_added = [f"Enjoyed '{top}' during cat exploration."]
            self.memory.update_soul(facts_to_add=facts_added, increment_dream=True)

        count = self.memory.mark_episodes_consolidated()
        return {"consolidated": count, "facts_added": facts_added}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self.is_running(),
                "tick_count": self._tick_count,
                "session": self.session_progress(),
                "drives": {k: round(v, 2) for k, v in self.drives.items()},
                "brain_backend": {
                    "provider": self._brain_backend["provider"],
                    "model": self._brain_backend["model"],
                }
                if self._brain_backend
                else None,
                "vision_backend": {
                    "provider": self._vision_backend["provider"],
                    "model": self._vision_backend["model"],
                }
                if self._vision_backend
                else None,
                "last_state": self._last_state,
            }
