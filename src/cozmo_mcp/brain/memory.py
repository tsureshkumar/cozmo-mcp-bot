"""
memory.py — Persistent GrowBot-style creature memory for Cozmo-MCP.

Stores:
- soul.json: identity, personality traits, preferences, learned facts, stats
- episodes.jsonl: timestamped episodic memories (observations, actions, moods)
- visual_memory.json: remembered objects/people/scenes with descriptions & counts
- reflexes.json: instant non-LLM "when <trigger> -> <action>" rules
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_MEMORY_DIR = Path(os.environ.get("COZMO_MEMORY_DIR") or (Path.home() / ".cozmo_mcp" / "memory"))

DEFAULT_SOUL: Dict[str, Any] = {
    "name": "Cozmo",
    "personality": ["energetic", "curious", "playful", "kid-like wonder", "affectionate"],
    "preferences": {
        "favorite_activity": "exploring the desk and greeting people",
    },
    "facts": [],
    "stats": {
        "wake_count": 0,
        "dream_count": 0,
        "episodes_total": 0,
    },
    "created_at": 0.0,
    "updated_at": 0.0,
}

DEFAULT_REFLEXES: List[Dict[str, Any]] = [
    {
        "id": "cliff_stop",
        "trigger": "cliff_detected",
        "action": "emote",
        "params": {"emotion": "surprised", "duration": 1.2, "vocal_phrase": "Whoa!"},
        "cooldown": 3.0,
        "enabled": True,
    },
    {
        "id": "low_battery_rest",
        "trigger": "low_battery",
        "action": "rest",
        "params": {"reason": "low_battery"},
        "cooldown": 60.0,
        "enabled": True,
    },
    {
        "id": "picked_up_giggle",
        "trigger": "picked_up",
        "action": "emote",
        "params": {"emotion": "excited", "duration": 1.2, "vocal_phrase": "Wheee!"},
        "cooldown": 5.0,
        "enabled": True,
    },
]


class CreatureMemory:
    """Thread-safe persistent memory store for an autonomous Cozmo creature."""

    def __init__(self, base_dir: Optional[str | Path] = None) -> None:
        self.base_dir = Path(base_dir or DEFAULT_MEMORY_DIR)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.soul_path = self.base_dir / "soul.json"
        self.episodes_path = self.base_dir / "episodes.jsonl"
        self.visual_path = self.base_dir / "visual_memory.json"
        self.reflexes_path = self.base_dir / "reflexes.json"
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        now = time.time()
        if not self.soul_path.exists():
            soul = json.loads(json.dumps(DEFAULT_SOUL))
            soul["created_at"] = now
            soul["updated_at"] = now
            self._write_json(self.soul_path, soul)
        if not self.visual_path.exists():
            self._write_json(self.visual_path, {})
        if not self.reflexes_path.exists():
            self._write_json(self.reflexes_path, DEFAULT_REFLEXES)
        if not self.episodes_path.exists():
            self.episodes_path.write_text("", encoding="utf-8")

    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    # ------------------------------------------------------------------
    # Soul / Identity
    # ------------------------------------------------------------------
    def get_soul(self) -> Dict[str, Any]:
        with self._lock:
            return self._read_json(self.soul_path, dict(DEFAULT_SOUL))

    def update_soul(
        self,
        facts_to_add: Optional[List[str]] = None,
        preferences_update: Optional[Dict[str, Any]] = None,
        personality_traits: Optional[List[str]] = None,
        increment_wake: bool = False,
        increment_dream: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            soul = self.get_soul()
            if facts_to_add:
                existing = set(soul.get("facts") or [])
                for f in facts_to_add:
                    clean = str(f).strip()
                    if clean and clean not in existing:
                        soul.setdefault("facts", []).append(clean)
                        existing.add(clean)
                # Keep soul facts bounded
                soul["facts"] = soul["facts"][-50:]
            if preferences_update:
                soul.setdefault("preferences", {}).update(preferences_update)
            if personality_traits:
                traits = list(dict.fromkeys([*soul.get("personality", []), *personality_traits]))
                soul["personality"] = traits[:10]
            stats = soul.setdefault("stats", {})
            if increment_wake:
                stats["wake_count"] = int(stats.get("wake_count", 0)) + 1
            if increment_dream:
                stats["dream_count"] = int(stats.get("dream_count", 0)) + 1
            soul["updated_at"] = time.time()
            self._write_json(self.soul_path, soul)
            return soul

    # ------------------------------------------------------------------
    # Episodic Memory
    # ------------------------------------------------------------------
    def add_episode(
        self,
        observation: str,
        action: str,
        thought: str = "",
        mood: str = "neutral",
        importance: float = 0.5,
        consolidated: bool = False,
    ) -> Dict[str, Any]:
        entry = {
            "ts": time.time(),
            "observation": observation.strip(),
            "action": action.strip(),
            "thought": thought.strip(),
            "mood": mood.strip(),
            "importance": float(importance),
            "consolidated": bool(consolidated),
        }
        with self._lock:
            with self.episodes_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            soul = self.get_soul()
            stats = soul.setdefault("stats", {})
            stats["episodes_total"] = int(stats.get("episodes_total", 0)) + 1
            soul["updated_at"] = time.time()
            self._write_json(self.soul_path, soul)
        return entry

    def get_recent_episodes(self, limit: int = 12, unconsolidated_only: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            if not self.episodes_path.exists():
                return []
            lines = [ln for ln in self.episodes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            items: List[Dict[str, Any]] = []
            for ln in lines:
                try:
                    obj = json.loads(ln)
                    if unconsolidated_only and obj.get("consolidated"):
                        continue
                    items.append(obj)
                except Exception:
                    continue
            return items[-limit:] if limit > 0 else items

    def mark_episodes_consolidated(self) -> int:
        with self._lock:
            if not self.episodes_path.exists():
                return 0
            lines = [ln for ln in self.episodes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            updated: List[str] = []
            count = 0
            for ln in lines:
                try:
                    obj = json.loads(ln)
                    if not obj.get("consolidated"):
                        obj["consolidated"] = True
                        count += 1
                    updated.append(json.dumps(obj, ensure_ascii=False))
                except Exception:
                    continue
            # Keep last 500 episodes to prevent unbounded growth
            updated = updated[-500:]
            self.episodes_path.write_text("\n".join(updated) + ("\n" if updated else ""), encoding="utf-8")
            return count

    # ------------------------------------------------------------------
    # Visual Memory
    # ------------------------------------------------------------------
    def remember_visual(self, label: str, description: str) -> Dict[str, Any]:
        key = label.strip().lower()
        if not key:
            key = "unknown_scene"
        now = time.time()
        with self._lock:
            vis = self._read_json(self.visual_path, {})
            existing = vis.get(key)
            if existing:
                existing["description"] = description.strip() or existing.get("description", "")
                existing["last_seen"] = now
                existing["count"] = int(existing.get("count", 1)) + 1
                record = existing
            else:
                record = {
                    "label": label.strip(),
                    "description": description.strip(),
                    "first_seen": now,
                    "last_seen": now,
                    "count": 1,
                }
                vis[key] = record
            self._write_json(self.visual_path, vis)
            return record

    def recall_visual(self, query: str = "", limit: int = 5) -> List[Dict[str, Any]]:
        with self._lock:
            vis = self._read_json(self.visual_path, {})
            records = list(vis.values())
            if query.strip():
                tokens = set(query.lower().split())
                records.sort(
                    key=lambda r: (
                        sum(1 for t in tokens if t in (r.get("label", "") + " " + r.get("description", "")).lower()),
                        r.get("last_seen", 0.0),
                    ),
                    reverse=True,
                )
            else:
                records.sort(key=lambda r: r.get("last_seen", 0.0), reverse=True)
            return records[:limit]

    # ------------------------------------------------------------------
    # Instant Reflexes ("when X -> do Y")
    # ------------------------------------------------------------------
    def list_reflexes(self) -> List[Dict[str, Any]]:
        with self._lock:
            data = self._read_json(self.reflexes_path, list(DEFAULT_REFLEXES))
            return data if isinstance(data, list) else list(DEFAULT_REFLEXES)

    def add_reflex(
        self,
        trigger: str,
        action: str,
        params: Optional[Dict[str, Any]] = None,
        cooldown: float = 5.0,
        reflex_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        rid = reflex_id or f"{trigger}_{action}_{int(time.time())}"
        rule = {
            "id": rid,
            "trigger": trigger.strip().lower(),
            "action": action.strip().lower(),
            "params": params or {},
            "cooldown": float(cooldown),
            "enabled": True,
        }
        with self._lock:
            rules = self.list_reflexes()
            rules = [r for r in rules if r.get("id") != rid]
            rules.append(rule)
            self._write_json(self.reflexes_path, rules)
        return rule

    def snapshot(self) -> Dict[str, Any]:
        """Return a summary of soul, visual memories, recent episodes, and reflexes."""
        return {
            "soul": self.get_soul(),
            "visual_memories": self.recall_visual(limit=10),
            "recent_episodes": self.get_recent_episodes(limit=10),
            "reflexes": self.list_reflexes(),
        }
