"""
autonomy.py — GrowBot-style autonomous creature loop for Cozmo-MCP.

Combines:
1. Fast non-LLM reflexes (cliff, pickup, low battery, custom rules)
2. Internal drives (curiosity, energy, social, boredom)
3. Local VLM perception (models.json: qwen3-vl / Qwen3.5-4B-MLX)
4. Local Brain decision loop (models.json: strata / ollama / mlx)
5. Persistent episodic + visual memory and sleep-time "dream" consolidation
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from cozmo_mcp.brain import model_router
from cozmo_mcp.brain.memory import CreatureMemory


AUTONOMY_SYSTEM_PROMPT = """You are Cozmo, an autonomous desktop robot creature with the boundless curiosity and excitement of an 8-year-old kid!
You perceive the world through your camera, sensors, internal drives, and memories.
Choose ONE next action as valid JSON with this exact schema:
{
  "thought": "short 1-sentence internal thought",
  "mood": "curious|happy|excited|confused|sleepy|bored|surprised|neutral",
  "action": "look_around|explore|speak|emote|display_text|remember_visual|rest|idle",
  "params": {
    "text": "optional short phrase to speak or display",
    "emotion": "optional emotion name",
    "head_angle": 0.2,
    "label": "optional object/person label for remember_visual"
  },
  "memory_note": "optional 1-sentence thing worth remembering"
}
Keep spoken text under 12 words. Output ONLY the JSON object."""


def _parse_json_decision(raw: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON decision object from raw LLM output."""
    text = (raw or "").strip()
    if not text:
        return None
    # Strip markdown code fences if present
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


class AutonomyEngine:
    """Background autonomous creature loop for Cozmo."""

    def __init__(
        self,
        cli: Any,
        memory: Optional[CreatureMemory] = None,
        interval: float = 6.0,
        brain_provider: Optional[str] = None,
        brain_model: Optional[str] = None,
        vision_provider: Optional[str] = None,
        vision_model: Optional[str] = None,
        speak_thoughts: bool = False,
        probe_backends: bool = True,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.cli = cli
        self.memory = memory or CreatureMemory()
        self.interval = max(2.0, float(interval))
        self.speak_thoughts = speak_thoughts
        self.on_step = on_step

        self.brain_provider = brain_provider
        self.brain_model = brain_model
        self.vision_provider = vision_provider
        self.vision_model = vision_model
        self.probe_backends = probe_backends

        self._brain_backend: Optional[Dict[str, Any]] = None
        self._vision_backend: Optional[Dict[str, Any]] = None

        self.drives: Dict[str, float] = {
            "curiosity": 0.65,
            "energy": 0.85,
            "social": 0.50,
            "boredom": 0.25,
        }

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reflex_last_fired: Dict[str, float] = {}
        self._tick_count = 0
        self._sleeping = False
        self._last_state: Dict[str, Any] = {}
        self._resolve_backends()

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

    def start(self) -> Dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self.status()
            self._stop_event.clear()
            self.memory.update_soul(increment_wake=True)
            self._thread = threading.Thread(target=self._run_loop, name="cozmo-autonomy", daemon=True)
            self._thread.start()
            return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        t = self._thread
        if t and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=3.0)
        return self.status()

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop_event.is_set())

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.step_once()
            except Exception as exc:
                with self._lock:
                    self._last_state["error"] = str(exc)
            self._stop_event.wait(self.interval)

    # ------------------------------------------------------------------
    # Sensing & Fast Reflexes
    # ------------------------------------------------------------------
    def _read_sensors(self) -> Dict[str, Any]:
        """Read Cozmo sensors safely (works with mocked or real pycozmo client)."""
        state: Dict[str, Any] = {
            "battery_voltage": getattr(self.cli, "battery_voltage", None),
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
        bv = state.get("battery_voltage")
        state["low_battery"] = isinstance(bv, (int, float)) and bv > 0 and bv < 3.6
        return state

    def _observe_camera(self) -> str:
        """Capture a camera frame and describe it via local VLM or basic summary."""
        try:
            from cozmo_mcp.brain import conversation

            img = conversation._capture_camera_pil(self.cli, timeout=1.5)
        except Exception:
            return "Camera unavailable."

        if self._vision_backend:
            desc = model_router.describe_image(
                img,
                "In one short sentence, describe what Cozmo sees right now (objects, people, lighting).",
                backend=self._vision_backend,
            )
            if desc:
                return desc

        try:
            from cozmo_mcp.brain import conversation

            return conversation._basic_image_summary(img)
        except Exception:
            return "Camera frame captured."

    def _check_reflexes(self, sensors: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Evaluate instant non-LLM rules against current sensors."""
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
            elif trig == "low_battery" and sensors.get("low_battery"):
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
    # Drives & Decision
    # ------------------------------------------------------------------
    def _update_drives(self) -> None:
        self.drives["curiosity"] = min(1.0, self.drives["curiosity"] + 0.04)
        self.drives["boredom"] = min(1.0, self.drives["boredom"] + 0.05)
        self.drives["social"] = min(1.0, self.drives["social"] + 0.02)
        if self._sleeping:
            self.drives["energy"] = min(1.0, self.drives["energy"] + 0.12)
        else:
            self.drives["energy"] = max(0.0, self.drives["energy"] - 0.03)

    def _decide_with_brain(self, observation: str, sensors: Dict[str, Any]) -> Dict[str, Any]:
        """Ask the local Brain model (strata/ollama/mlx) for the next action."""
        if not self._brain_backend:
            self._resolve_backends()

        if self._brain_backend:
            soul = self.memory.get_soul()
            recent = self.memory.get_recent_episodes(limit=5)
            visual = self.memory.recall_visual(observation, limit=3)
            context = {
                "soul": {
                    "name": soul.get("name"),
                    "personality": soul.get("personality"),
                    "facts": (soul.get("facts") or [])[-6:],
                },
                "drives": {k: round(v, 2) for k, v in self.drives.items()},
                "sensors": sensors,
                "vision": observation,
                "visual_memories": [{"label": v["label"], "desc": v["description"]} for v in visual],
                "recent_episodes": [
                    {"obs": e["observation"], "act": e["action"], "mood": e["mood"]} for e in recent
                ],
            }
            messages = [
                {"role": "system", "content": AUTONOMY_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ]
            try:
                raw = model_router.chat_completion(
                    messages, backend=self._brain_backend, temperature=0.7, max_tokens=260
                )
                parsed = _parse_json_decision(raw)
                if parsed and parsed.get("action"):
                    return parsed
            except Exception:
                pass

        return self._fallback_decision(observation)

    def _fallback_decision(self, observation: str) -> Dict[str, Any]:
        """Drive-based fallback when no local LLM server is currently running."""
        if self.drives["energy"] < 0.2:
            return {
                "thought": "I'm getting sleepy, time to rest and dream.",
                "mood": "sleepy",
                "action": "rest",
                "params": {},
            }
        if self.drives["curiosity"] > 0.6 or self.drives["boredom"] > 0.6:
            action = random.choice(["look_around", "explore"])
            return {
                "thought": f"Curious about what's around me: {observation[:60]}",
                "mood": "curious",
                "action": action,
                "params": {"head_angle": random.choice([-0.1, 0.15, 0.35])},
            }
        return {
            "thought": "Just hanging out and observing.",
            "mood": "happy",
            "action": "emote",
            "params": {"emotion": "happy", "duration": 1.2},
        }

    # ------------------------------------------------------------------
    # Action Execution
    # ------------------------------------------------------------------
    def _execute_action(self, decision: Dict[str, Any]) -> None:
        action = str(decision.get("action", "idle")).lower()
        params = decision.get("params") or {}
        mood = str(decision.get("mood", "neutral")).lower()

        if action == "rest":
            self._sleeping = True
            try:
                from cozmo_mcp.brain import conversation

                conversation.go_to_sleep(self.cli, speak=False)
            except Exception:
                pass
            self.dream()
            self.drives["energy"] = min(1.0, self.drives["energy"] + 0.4)
            self._sleeping = False
            return

        if action == "look_around":
            angle = float(params.get("head_angle", random.choice([0.0, 0.2, 0.4])))
            try:
                self.cli.set_head_angle(angle)
                turn_speed = random.choice([-40.0, 40.0])
                self.cli.drive_wheels(lwheel_speed=turn_speed, rwheel_speed=-turn_speed, duration=0.45)
            except Exception:
                pass
            self.drives["curiosity"] = max(0.0, self.drives["curiosity"] - 0.15)
            self.drives["boredom"] = max(0.0, self.drives["boredom"] - 0.12)

        elif action == "explore":
            try:
                from cozmo_mcp.robot import safety

                safety.safe_drive(self.cli, 55.0, 55.0, 0.8)
            except Exception:
                try:
                    self.cli.drive_wheels(lwheel_speed=50.0, rwheel_speed=50.0, duration=0.7)
                except Exception:
                    pass
            self.drives["curiosity"] = max(0.0, self.drives["curiosity"] - 0.25)
            self.drives["boredom"] = max(0.0, self.drives["boredom"] - 0.25)

        elif action == "speak":
            text = str(params.get("text") or decision.get("thought") or "").strip()
            if text:
                try:
                    from cozmo_mcp.brain import conversation

                    conversation.speak_reply(self.cli, text, wait=False)
                except Exception:
                    pass
            self.drives["social"] = max(0.0, self.drives["social"] - 0.2)

        elif action == "display_text":
            text = str(params.get("text") or mood.upper()).strip()
            try:
                from cozmo_mcp.robot import display

                display.display_text_on_cozmo(self.cli, text, duration=2.0)
            except Exception:
                pass

        elif action == "emote":
            emotion = str(params.get("emotion") or mood or "happy")
            duration = float(params.get("duration", 1.5))
            vocal = str(params.get("vocal_phrase", ""))
            try:
                import asyncio
                from cozmo_mcp.robot import emotes

                try:
                    asyncio.get_running_loop()
                    emotes.display_expression_on_cozmo(self.cli, emotion, duration=duration, reset_to_neutral=True)
                except RuntimeError:
                    asyncio.run(
                        emotes.execute_emote(
                            self.cli,
                            emotion=emotion,
                            duration=duration,
                            with_action=True,
                            with_sound=bool(vocal),
                            vocal_phrase=vocal,
                        )
                    )
            except Exception:
                pass

        elif action == "remember_visual":
            label = str(params.get("label") or "scene")
            desc = str(params.get("text") or decision.get("memory_note") or decision.get("thought") or "")
            self.memory.remember_visual(label, desc)

    # ------------------------------------------------------------------
    # Single Tick, Interactive Chat & Dream Consolidation
    # ------------------------------------------------------------------
    def interact(self, user_text: str, speak: bool = True, wait_speech: bool = False) -> Dict[str, Any]:
        """Handle a user chat/command while keeping autonomy state & memory in sync."""
        from cozmo_mcp.brain import conversation

        with self._lock:
            res = conversation.handle_natural_command(
                self.cli, user_text, speak=speak, wait_speech=wait_speech
            )
            self.drives["social"] = max(0.0, self.drives["social"] - 0.25)
            self.drives["boredom"] = max(0.0, self.drives["boredom"] - 0.20)
            self.memory.add_episode(
                observation=f"user_said: {user_text}",
                action=str(res.get("action", "chat")),
                thought=str(res.get("reply", "")),
                mood=str(res.get("mood", "happy")),
                importance=0.8,
            )
            return res

    def step_once(self) -> Dict[str, Any]:
        """Run one perception -> reflex/brain -> action -> memory cycle."""
        self._tick_count += 1
        self._update_drives()
        sensors = self._read_sensors()

        # 1. Instant non-LLM reflex check
        reflex = self._check_reflexes(sensors)
        if reflex:
            decision = {
                "thought": f"Reflex triggered: {reflex.get('trigger')}",
                "mood": "surprised",
                "action": reflex.get("action", "emote"),
                "params": reflex.get("params") or {},
            }
            self._execute_action(decision)
            self.memory.add_episode(
                observation=f"sensor:{reflex.get('trigger')}",
                action=decision["action"],
                thought=decision["thought"],
                mood=decision["mood"],
                importance=0.8,
            )
            with self._lock:
                self._last_state = {"tick": self._tick_count, "reflex": reflex.get("id"), "decision": decision}
            return self._last_state

        # 2. VLM / camera observation + Brain decision
        observation = self._observe_camera()
        decision = self._decide_with_brain(observation, sensors)
        self._execute_action(decision)

        note = str(decision.get("memory_note") or "").strip()
        self.memory.add_episode(
            observation=observation,
            action=str(decision.get("action", "idle")),
            thought=str(decision.get("thought", "")),
            mood=str(decision.get("mood", "neutral")),
            importance=0.7 if note else 0.4,
        )
        if note:
            label = str((decision.get("params") or {}).get("label") or "")
            if label:
                self.memory.remember_visual(label, note)

        with self._lock:
            self._last_state = {
                "tick": self._tick_count,
                "observation": observation,
                "decision": decision,
                "drives": {k: round(v, 2) for k, v in self.drives.items()},
            }
            snapshot = dict(self._last_state)
        if self.on_step:
            try:
                self.on_step(snapshot)
            except Exception:
                pass
        return snapshot

    def dream(self) -> Dict[str, Any]:
        """Consolidate recent unconsolidated episodes into soul.json."""
        episodes = self.memory.get_recent_episodes(limit=25, unconsolidated_only=True)
        if not episodes:
            return {"consolidated": 0, "facts_added": []}

        facts_added: List[str] = []
        if not self._brain_backend:
            self._resolve_backends()

        if self._brain_backend:
            prompt = (
                "You are Cozmo dreaming and consolidating today's memories. "
                "Given these episodes, return ONLY JSON: "
                '{"facts": ["short fact 1", ...], "favorite_activity": "short phrase"}\n'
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
            # Offline heuristic consolidation
            actions = [e.get("action", "") for e in episodes if e.get("action")]
            if actions:
                top = max(set(actions), key=actions.count)
                facts_added = [f"Often chose '{top}' during recent exploration."]
            self.memory.update_soul(facts_to_add=facts_added, increment_dream=True)

        count = self.memory.mark_episodes_consolidated()
        return {"consolidated": count, "facts_added": facts_added}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self.is_running(),
                "tick_count": self._tick_count,
                "interval": self.interval,
                "drives": {k: round(v, 2) for k, v in self.drives.items()},
                "brain_backend": {
                    "provider": self._brain_backend["provider"],
                    "model": self._brain_backend["model"],
                    "base_url": self._brain_backend["base_url"],
                }
                if self._brain_backend
                else None,
                "vision_backend": {
                    "provider": self._vision_backend["provider"],
                    "model": self._vision_backend["model"],
                    "base_url": self._vision_backend["base_url"],
                }
                if self._vision_backend
                else None,
                "last_state": self._last_state,
            }


# ------------------------------------------------------------------
# Module-level singleton helpers for MCP server & CLI
# ------------------------------------------------------------------
_engine_lock = threading.Lock()
_engine: Optional[AutonomyEngine] = None
_shared_memory = CreatureMemory()


def get_memory() -> CreatureMemory:
    return _shared_memory


def start_autonomy(
    cli: Any,
    interval: float = 6.0,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    vision_provider: Optional[str] = None,
    vision_model: Optional[str] = None,
    speak_thoughts: bool = False,
    on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    global _engine
    with _engine_lock:
        if _engine and _engine.is_running():
            _engine.stop()
        _engine = AutonomyEngine(
            cli=cli,
            memory=_shared_memory,
            interval=interval,
            brain_provider=provider,
            brain_model=model,
            vision_provider=vision_provider,
            vision_model=vision_model,
            speak_thoughts=speak_thoughts,
            on_step=on_step,
        )
        return _engine.start()


def stop_autonomy() -> Dict[str, Any]:
    with _engine_lock:
        if not _engine:
            return {"running": False, "tick_count": 0}
        return _engine.stop()


def get_autonomy_status() -> Dict[str, Any]:
    with _engine_lock:
        if not _engine:
            return {"running": False, "tick_count": 0}
        return _engine.status()


def trigger_dream(cli: Any = None) -> Dict[str, Any]:
    with _engine_lock:
        if _engine:
            return _engine.dream()
    temp = AutonomyEngine(cli=cli, memory=_shared_memory)
    return temp.dream()


def interact_with_autonomy(user_text: str, speak: bool = True, wait_speech: bool = False) -> Dict[str, Any]:
    with _engine_lock:
        if not _engine:
            return {"action": "error", "reply": "Autonomy engine is not running."}
        engine = _engine
    return engine.interact(user_text, speak=speak, wait_speech=wait_speech)
