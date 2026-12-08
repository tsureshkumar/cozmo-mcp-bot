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


CAT_SYSTEM_PROMPT = """You are Cozmo, an autonomous desktop robot with the personality of a curious, playful, slightly sassy house cat!
You perceive the world through your camera, motion detection, battery level, sensors, internal cat drives, and persistent memories.
You love prowling around, stretching your paws (lift), batting at things, pouncing on movement, chirping/meowing, showing moods on your OLED face, and taking cozy catnaps when battery is low.
Choose ONE next action as valid JSON with this exact schema:
{
  "thought": "short 1-sentence cat thought",
  "mood": "curious|happy|excited|playful|sleepy|bored|surprised|annoyed|neutral",
  "action": "prowl|pounce|bat_paw|stretch|zoomies|look_around|birdwatch|meow|display_mood|remember_visual|catnap",
  "params": {
    "text": "optional short cat phrase (<10 words) to meow/speak or show on display",
    "emotion": "optional expression name",
    "head_angle": 0.2,
    "label": "optional object/person label for remember_visual"
  },
  "memory_note": "optional 1-sentence thing worth remembering"
}
Respect the battery_tier:
- high: energetic actions (zoomies, pounce, prowl, bat_paw, stretch, birdwatch)
- medium: balanced curiosity (prowl, look_around, bat_paw, stretch, meow, display_mood)
- low: conserve motors! Prefer stationary actions (catnap, meow, display_mood, look_around)
- critical: always choose catnap
Output ONLY the JSON object."""


CAT_TRAITS = ["cat-like", "curious", "playful", "independent", "affectionate"]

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
    ) -> None:
        self.cli = cli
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

        self.drives: Dict[str, float] = {
            "curiosity": 0.70,
            "playfulness": 0.75,
            "energy": 0.85,
            "affection": 0.55,
            "boredom": 0.20,
        }

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._session_start: float = time.time()
        self._tick_count: int = 0
        self._recent_actions: List[str] = []
        self._prev_frame_gray: Any = None
        self._last_vision_text: Optional[str] = None
        self._last_vision_time: float = 0.0
        self._last_state: Dict[str, Any] = {}
        self._reflex_last_fired: Dict[str, float] = {}
        self._critical_shutdown_triggered = False

        self._ensure_cat_soul()
        self._resolve_backends()

    def _ensure_cat_soul(self) -> None:
        """Merge cat personality traits & learning structures into persistent soul.json."""
        soul = self.memory.get_soul()
        prefs = soul.get("preferences") or {}
        updates: Dict[str, Any] = {}
        if "action_scores" not in prefs:
            updates["action_scores"] = {}
        if not prefs.get("persona"):
            updates["persona"] = "cat"
        self.memory.update_soul(
            personality_traits=CAT_TRAITS,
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
            self._thread = threading.Thread(target=self._run_loop, name="cozmo-cat-pet", daemon=True)
            self._thread.start()
            return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        t = self._thread
        if t and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=4.0)
        return self.status()

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop_event.is_set())

    def current_interval(self, battery_tier: str) -> float:
        """Adapt tick pacing based on battery level."""
        if battery_tier == "high":
            return max(3.5, self.base_interval * 0.9)
        if battery_tier == "low":
            return max(10.0, self.base_interval * 2.0)
        if battery_tier == "critical":
            return max(12.0, self.base_interval * 2.5)
        return self.base_interval * 1.25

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
                interval = self.current_interval(str(batt.get("tier", "medium")))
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

    def _observe_camera(self) -> Dict[str, Any]:
        """Capture camera frame, compute motion score, and describe via VLM or basic summary."""
        try:
            from cozmo_mcp.brain import conversation

            img = conversation._capture_camera_pil(self.cli, timeout=1.5)
        except Exception:
            return {"description": "Camera unavailable.", "motion_score": 0.0}

        motion_score = 0.0
        try:
            import numpy as np

            gray = np.asarray(img.convert("L").resize((64, 48)), dtype=np.float32)
            if self._prev_frame_gray is not None and self._prev_frame_gray.shape == gray.shape:
                motion_score = float(np.mean(np.abs(gray - self._prev_frame_gray)) / 255.0)
            self._prev_frame_gray = gray
        except Exception:
            pass

        desc = None
        now = time.monotonic()
        if (
            self._last_vision_text
            and motion_score < 0.015
            and (now - self._last_vision_time) < 20.0
        ):
            return {"description": self._last_vision_text, "motion_score": round(motion_score, 3)}

        if self._vision_backend:
            desc = model_router.describe_image(
                img,
                "In one short sentence, describe what a curious cat-robot sees right now (people, hands, toys, objects, lighting).",
                backend=self._vision_backend,
            )
        if not desc:
            try:
                from cozmo_mcp.brain import conversation

                desc = conversation._basic_image_summary(img)
            except Exception:
                desc = "Camera frame captured."

        self._last_vision_text = desc
        self._last_vision_time = now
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
                {"role": "system", "content": CAT_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ]
            try:
                raw = model_router.chat_completion(
                    messages, backend=self._brain_backend, temperature=0.8, max_tokens=240
                )
                parsed = _parse_json_decision(raw)
                if parsed and parsed.get("action"):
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
        return {
            "thought": f"Cat instinct chose {action} (battery={battery_tier}, motion={motion_score:.2f}).",
            "mood": mood_map.get(action, "curious"),
            "action": action,
            "params": {"text": random.choice(CAT_SOUNDS.get(action, ["Meow!"]))},
        }

    # ------------------------------------------------------------------
    # Full Hardware Execution (Display, Camera, Wheels, Speaker, Hands)
    # ------------------------------------------------------------------
    def _speak(self, phrase: str, pitch: float = 1.25) -> None:
        if not phrase:
            return
        try:
            from cozmo_mcp.robot import voice

            wav_data = voice.synthesize_speech_to_cozmo_wav(
                text=phrase, cozmo_voice=True, speed=1.15, pitch=pitch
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
        action = str(decision.get("action", "look_around")).lower()
        params = decision.get("params") or {}
        mood = str(decision.get("mood", "curious")).lower()
        phrase = str(params.get("text") or random.choice(CAT_SOUNDS.get(action, ["Meow!"]))).strip()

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

        # 2. Camera perception + drives + autonomous decision
        cam = self._observe_camera()
        observation = cam["description"]
        motion_score = cam["motion_score"]
        self._update_drives(str(batt["tier"]), motion_score)

        decision = self._decide_with_brain(observation, motion_score, sensors, session)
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
