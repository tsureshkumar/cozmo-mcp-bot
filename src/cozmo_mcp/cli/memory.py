"""
cli/memory.py — Inspect and summarize Cozmo's persistent memories and learnings.

Supports both offline structured terminal summaries and optional LLM-powered
narrative summaries via model_router.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from cozmo_mcp.brain import model_router
from cozmo_mcp.brain.memory import CreatureMemory, DEFAULT_MEMORY_DIR


def _load_episodes(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    episodes: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            episodes.append(json.loads(line))
        except Exception:
            continue
    return episodes


def _resolve_memory_dir(explicit: Optional[str], persona: Optional[str]) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    default_dir = Path(DEFAULT_MEMORY_DIR)
    cozmo_user_dir = Path("/home/cozmo/.cozmo_mcp/memory")
    base = cozmo_user_dir if (not (default_dir / "episodes.jsonl").is_file() and cozmo_user_dir.is_dir()) else default_dir
    if persona:
        return base / persona.strip().lower()
    return base


def _format_plain_report(
    mem_dir: Path,
    soul: Dict[str, Any],
    visuals: Dict[str, Any],
    reflexes: List[Dict[str, Any]],
    episodes: List[Dict[str, Any]],
    recent_limit: int,
) -> str:
    prefs = soul.get("preferences") or {}
    stats = soul.get("stats") or {}
    traits = soul.get("personality") or []
    facts = soul.get("facts") or []
    scores = prefs.get("action_scores") or {}

    action_counts = Counter(str(e.get("action") or "?") for e in episodes)
    mood_counts = Counter(str(e.get("mood") or "?") for e in episodes)

    lines: List[str] = []
    lines.append(f"=== Cozmo Memory Report ({mem_dir}) ===")
    lines.append(
        f"Name: {soul.get('name', 'Cozmo')} | Persona: {prefs.get('persona', 'default')} | "
        f"Wakes: {stats.get('wake_count', 0)} | Dreams: {stats.get('dream_count', 0)} | Episodes: {len(episodes)}"
    )
    if prefs.get("persona_description"):
        lines.append(f"Persona profile: {prefs['persona_description']}")
    if prefs.get("favorite_activity"):
        lines.append(f"Favorite activity: {prefs['favorite_activity']}")

    if traits:
        trait_str = ", ".join(str(t) for t in traits) if isinstance(traits, list) else str(traits)
        lines.append(f"\n[Traits]\n  {trait_str}")

    if scores:
        top_scores = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        lines.append("\n[Learned Action Scores]\n  " + ", ".join(f"{k}:{v}" for k, v in top_scores))

    lines.append(f"\n[World Knowledge / Facts ({len(facts)})]")
    if facts:
        for f in facts[-15:]:
            lines.append(f"  - {f}")
    else:
        lines.append("  (none consolidated yet)")

    lines.append(f"\n[Visual Memories ({len(visuals)})]")
    if visuals:
        for label, entry in list(visuals.items())[-10:]:
            desc = entry.get("description") if isinstance(entry, dict) else str(entry)
            lines.append(f"  - {label}: {desc}")
    else:
        lines.append("  (none yet)")

    if episodes:
        lines.append(
            "\n[Activity Breakdown]\n"
            f"  Top actions: {', '.join(f'{k}({v})' for k, v in action_counts.most_common(6))}\n"
            f"  Top moods:   {', '.join(f'{k}({v})' for k, v in mood_counts.most_common(5))}"
        )
        lines.append(f"\n[Recent Episodes (last {min(recent_limit, len(episodes))})]")
        for ep in episodes[-recent_limit:]:
            ts = ep.get("timestamp")
            tstr = datetime.fromtimestamp(ts).strftime("%H:%M:%S") if isinstance(ts, (int, float)) else "?"
            obs = str(ep.get("observation") or "")[:65]
            lines.append(
                f"  [{tstr}] ({ep.get('mood', '?')}) {ep.get('action', '?')} | "
                f"saw={obs!r} | thought={str(ep.get('thought') or '')[:65]!r}"
            )

    lines.append(f"\n[Reflexes ({len(reflexes)})]")
    for r in reflexes:
        lines.append(f"  - {r.get('name', r.get('id', '?'))} (enabled={r.get('enabled', True)})")

    return "\n".join(lines)


def _summarize_with_llm(
    report: str,
    provider: Optional[str],
    model: Optional[str],
) -> Optional[str]:
    backend = model_router.select_backend(
        role="brain",
        preferred_provider=provider,
        preferred_model=model,
        probe=True,
    )
    if not backend:
        return None
    messages = [
        {
            "role": "system",
            "content": (
                "You are summarizing an autonomous Anki Cozmo robot's persistent memory. "
                "Write a concise, engaging summary covering: (1) its evolving personality and favorite habits, "
                "(2) what it has learned about the room/world, and (3) notable recent moments."
            ),
        },
        {"role": "user", "content": report[:3500]},
    ]
    try:
        return model_router.chat_completion(messages, backend=backend, temperature=0.5, max_tokens=550, timeout=90.0)
    except Exception as exc:
        print(f"[llm error] {exc}")
        return None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and summarize Cozmo's memories and learnings.")
    parser.add_argument("--persona", default=None, help="Inspect isolated memory for a specific persona (e.g., cat, grumpy, explorer)")
    parser.add_argument("--memory-dir", default=None, help="Memory directory (default: ~/.cozmo_mcp/memory or /home/cozmo/.cozmo_mcp/memory)")
    parser.add_argument("-n", "--episodes", type=int, default=8, help="Number of recent episodes to show (default: 8)")
    parser.add_argument("--llm", action="store_true", help="Also generate an LLM narrative summary")
    parser.add_argument("--provider", default=None, help="LLM provider override (e.g., llama_cpp, ollama)")
    parser.add_argument("--model", default=None, help="LLM model ID override")
    args = parser.parse_args(argv)

    mem_dir = _resolve_memory_dir(args.memory_dir, args.persona)
    if not mem_dir.exists():
        print(f"Memory directory not found: {mem_dir}")
        return 1

    try:
        mem = CreatureMemory(base_dir=mem_dir)
        soul = mem.get_soul()
        visuals = mem._read_json(mem.visual_path, {})
        reflexes = mem.list_reflexes()
        episodes = _load_episodes(mem.episodes_path)
    except PermissionError:
        print(f"Permission denied reading {mem_dir}. Try: sudo -u cozmo /home/tsureshkumar/cozmo/.venv/bin/cozmo-memory")
        return 1

    report = _format_plain_report(mem_dir, soul, visuals, reflexes, episodes, args.episodes)
    print(report)

    if args.llm:
        print("\n=== LLM Narrative Summary ===")
        summary = _summarize_with_llm(report, args.provider, args.model)
        print(summary or "(LLM backend unavailable; see offline report above.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
