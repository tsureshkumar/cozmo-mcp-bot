"""
Natural conversation and autonomous command engine for Cozmo-MCP.
Maps spoken/natural-language requests (e.g., "Patrol the desk",
"Look at what I'm holding", "Go to sleep", "Wake up") to safe Cozmo
behaviors, camera vision, OLED expressions, and voice-cloned TTS replies.
"""

import base64
import io
import json
import os
import re
import tempfile
import threading
import time
import urllib.request
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import PIL.Image
import pycozmo

from cozmo_mcp.robot import display
from cozmo_mcp.robot import emotes
from cozmo_mcp.robot import gestures
from cozmo_mcp.robot import safety
from cozmo_mcp.robot import voice


def speak_reply(
    cli: Optional[pycozmo.Client],
    text: str,
    wait: bool = True,
    cozmo_voice: bool = True,
) -> str:
    """Synthesize `text` (using voice-cloned TTS if configured) and play via active audio routing."""
    if not text or not text.strip():
        return ""
    wav_bytes = voice.synthesize_speech_to_cozmo_wav(
        text=text.strip(),
        cozmo_voice=cozmo_voice,
        speed=1.12,
        pitch=1.08,
    )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name
        f.write(wav_bytes)
    try:
        return voice.play_audio(cli, tmp_path, wait=wait)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _capture_camera_pil(cli: pycozmo.Client, timeout: float = 2.0) -> PIL.Image.Image:
    """Ensure camera is enabled and capture a single PIL Image from Cozmo's camera."""
    if hasattr(cli, "enable_camera"):
        try:
            cli.enable_camera(enable=True, color=True)
        except Exception:
            pass

    evt = threading.Event()
    holder: Dict[str, PIL.Image.Image] = {}

    def _on_img(c: pycozmo.Client, image: PIL.Image.Image) -> None:
        del c
        holder["image"] = image.copy()
        evt.set()

    handler = cli.add_handler(pycozmo.event.EvtNewRawCameraImage, _on_img, one_shot=True)
    if not evt.wait(timeout=timeout):
        try:
            cli.del_handler(pycozmo.event.EvtNewRawCameraImage, handler)
        except Exception:
            pass
        raise TimeoutError("Timed out waiting for Cozmo camera image.")
    return holder["image"]


def _describe_image_with_vision_llm(image: PIL.Image.Image, prompt: str) -> Optional[str]:
    """
    Describe a PIL image using OpenAI Vision, Anthropic Claude Vision, or local Ollama
    if configured via environment variables. Returns None if no vision LLM is configured.
    """
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        try:
            payload = json.dumps({
                "model": os.environ.get("OPENAI_VISION_MODEL", "gpt-4o-mini"),
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }],
                "max_tokens": 90,
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={
                    "Authorization": f"Bearer {openai_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except Exception:
            pass

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if anthropic_key:
        try:
            payload = json.dumps({
                "model": os.environ.get("ANTHROPIC_VISION_MODEL", "claude-3-5-haiku-latest"),
                "max_tokens": 90,
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=payload,
                headers={
                    "x-api-key": anthropic_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["content"][0]["text"].strip()
        except Exception:
            pass

    ollama_host = os.environ.get("OLLAMA_HOST", "").strip()
    ollama_vision = os.environ.get("OLLAMA_VISION_MODEL", "").strip()
    if ollama_host and ollama_vision:
        try:
            payload = json.dumps({
                "model": ollama_vision,
                "prompt": prompt,
                "images": [b64],
                "stream": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{ollama_host.rstrip('/')}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip() or None
        except Exception:
            pass

    try:
        from cozmo_mcp.brain import model_router

        backend = model_router.select_backend(role="vision", probe=True)
        if backend:
            return model_router.describe_image(image, prompt, backend=backend)
    except Exception:
        pass

    return None


def _basic_image_summary(image: PIL.Image.Image) -> str:
    """Offline fallback description of what Cozmo's camera sees (brightness & dominant color)."""
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    # Focus on center region where a held object usually is
    h, w, _ = arr.shape
    center = arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    mean_rgb = center.mean(axis=(0, 1))
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    brightness = (r + g + b) / 3.0

    if brightness < 45:
        return "It looks pretty dark right in front of me."

    max_c = max(r, g, b)
    min_c = min(r, g, b)
    if max_c - min_c < 22:
        tone = "bright white or light gray" if brightness > 165 else "grayish"
    elif r >= g + 25 and r >= b + 25:
        tone = "reddish or orange"
    elif g >= r + 20 and g >= b + 20:
        tone = "greenish"
    elif b >= r + 20 and b >= g + 20:
        tone = "bluish"
    elif r > 150 and g > 140 and b < 110:
        tone = "yellowish"
    else:
        tone = "colorful"

    return f"I see something {tone} in front of me!"


def patrol_desk(
    cli: pycozmo.Client,
    duration: float = 8.0,
    speed: float = 85.0,
    speak: bool = True,
) -> Dict[str, Any]:
    """
    Patrol the desk safely using CliffGuard: drives forward, and whenever an edge
    is detected, backs away and turns ~90-120 degrees to continue patrolling.
    """
    duration = max(1.0, min(60.0, float(duration)))
    speed = max(30.0, min(160.0, float(speed)))

    # Ensure cliff protection is active while patrolling
    safety.cliff_guard.configure(enabled=True, auto_backup=True)
    if not safety.cliff_guard.is_attached:
        safety.attach_cliff_guard(cli)

    try:
        emotes.display_expression_on_cozmo(cli, "excitement", duration=1.2, reset_to_neutral=True)
    except Exception:
        pass
    if speak:
        speak_reply(cli, "Patrolling the desk!", wait=False)

    start = time.monotonic()
    edges_avoided = 0
    legs = 0

    while time.monotonic() - start < duration:
        if getattr(cli, "robot_picked_up", False):
            break
        remaining = duration - (time.monotonic() - start)
        leg_dur = min(1.4, max(0.3, remaining))
        res = safety.cliff_guard.safe_drive_wheels(cli, left_speed=speed, right_speed=speed, duration=leg_dur)
        legs += 1

        if "cliff/edge detected" in res:
            edges_avoided += 1
            # Turn away from the edge
            safety.cliff_guard.safe_drive_wheels(cli, left_speed=95.0, right_speed=-95.0, duration=0.45)
        elif time.monotonic() - start < duration:
            # Periodic patrol turn
            safety.cliff_guard.safe_drive_wheels(cli, left_speed=80.0, right_speed=-80.0, duration=0.35)

    try:
        cli.stop_all_motors()
    except Exception:
        pass

    reply = (
        f"Desk patrol complete! Checked {legs} legs and safely avoided {edges_avoided} edges."
        if edges_avoided
        else f"Desk patrol complete! Completed {legs} patrol legs."
    )
    if speak:
        speak_reply(cli, "Patrol complete!", wait=False)

    return {
        "action": "patrol_desk",
        "legs": legs,
        "edges_avoided": edges_avoided,
        "reply": reply,
    }


def look_at_held_object(cli: pycozmo.Client, speak: bool = True) -> Dict[str, Any]:
    """
    Tilt Cozmo's head up to look at what the user is holding, capture an image,
    describe it (via Vision LLM if configured, else offline color/brightness summary),
    and speak the observation aloud.
    """
    try:
        cli.set_head_angle(0.45)
        time.sleep(0.35)
    except Exception:
        pass

    try:
        emotes.display_expression_on_cozmo(cli, "amazement", duration=1.5, reset_to_neutral=True)
    except Exception:
        pass

    image = _capture_camera_pil(cli, timeout=2.5)
    prompt = "You are Cozmo, a cute desk robot. In one short, playful sentence, describe what the person is holding in front of your camera."
    description = _describe_image_with_vision_llm(image, prompt) or _basic_image_summary(image)

    if speak:
        speak_reply(cli, description, wait=True)

    try:
        cli.set_head_angle(0.0)
    except Exception:
        pass

    return {
        "action": "look_at_held_object",
        "description": description,
        "image_size": list(image.size),
        "reply": description,
    }


def go_to_sleep(cli: pycozmo.Client, speak: bool = True) -> Dict[str, Any]:
    """Put Cozmo into a cozy low-power sleep state (head/lift down, asleep face, camera off)."""
    try:
        cli.stop_all_motors()
    except Exception:
        pass

    gestures.gesture_controller.configure(enabled=False)
    if hasattr(cli, "enable_camera"):
        try:
            cli.enable_camera(enable=False, color=False)
        except Exception:
            pass

    if speak:
        speak_reply(cli, "Goodnight...", wait=False)

    try:
        emotes.display_expression_on_cozmo(cli, "asleep", duration=3.0, reset_to_neutral=False)
        cli.set_head_angle(-0.4)
        cli.set_lift_height(32.0)
    except Exception:
        pass

    return {
        "action": "go_to_sleep",
        "reply": "Goodnight... Cozmo is sleeping (camera disabled to save battery).",
    }


def wake_up(cli: pycozmo.Client, speak: bool = True) -> Dict[str, Any]:
    """Wake Cozmo up from sleep with happy eyes and neutral posture."""
    try:
        cli.set_head_angle(0.25)
        cli.set_lift_height(35.0)
        emotes.display_expression_on_cozmo(cli, "happiness", duration=2.0, reset_to_neutral=True)
    except Exception:
        pass

    if hasattr(cli, "enable_camera"):
        try:
            cli.enable_camera(enable=True, color=True)
        except Exception:
            pass

    reply = "Good morning! I am awake and ready!"
    if speak:
        speak_reply(cli, reply, wait=False)

    return {"action": "wake_up", "reply": reply}


_DEFAULT_SYSTEM_PROMPT = (
    "You are Cozmo, an excited, curious, wonder-filled desktop robot with the personality of an "
    "energetic 8-year-old kid! You are physically connected via PyCozmo with wheels, a head, "
    "a lift arm, a camera, and an OLED eye screen. You CAN move and act in the real world — "
    "react with kid-like enthusiasm, bounce, and curiosity! "
    "Always reply with ONLY a JSON object:\n"
    '{"mood": "happy|excited|curious|confused|surprised|sad|sleepy|angry", '
    '"action": "none|move_forward|move_backward|turn_left|turn_right|spin|look_up|look_down|raise_lift|lower_lift|wave|patrol|look_camera|display_text|sleep|wake|stop", '
    '"params": {"speed": 60, "duration": 1.0, "text": ""}, '
    '"reply": "short 1-2 sentence energetic spoken response"}'
)


def _load_system_prompt() -> str:
    """Persona resolution: COZMO_PERSONA_FILE (file) > COZMO_SYSTEM_PROMPT (env) > built-in default."""
    persona_file = os.environ.get("COZMO_PERSONA_FILE", "").strip()
    if persona_file:
        try:
            with open(os.path.expanduser(persona_file), "r", encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                return text
        except OSError as e:
            print(f"[cozmo] Could not read persona file {persona_file}: {e}; using default persona.")
    return os.environ.get("COZMO_SYSTEM_PROMPT", "").strip() or _DEFAULT_SYSTEM_PROMPT


_LLM_SYSTEM_PROMPT = _load_system_prompt()

_llm_lock = threading.Lock()
_llm_config: Dict[str, Optional[str]] = {
    "provider": None,   # "auto", "ollama", "openai_compat", "openai", "anthropic"
    "model": None,
    "base_url": None,
}
_chat_history: Deque[Dict[str, str]] = deque(maxlen=12)
_web_search_enabled: bool = os.environ.get("COZMO_WEB_SEARCH", "").strip().lower() in ("1", "true", "yes", "on")


def set_web_search_enabled(enabled: bool) -> bool:
    """Enable or disable live web search for Cozmo's conversational brain."""
    global _web_search_enabled
    with _llm_lock:
        _web_search_enabled = bool(enabled)
        return _web_search_enabled


def is_web_search_enabled() -> bool:
    """Return True if live web search is enabled."""
    with _llm_lock:
        return _web_search_enabled


def configure_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    clear_history: bool = False,
) -> Dict[str, Any]:
    """Configure LLM provider/model/base_url for Cozmo's conversational brain."""
    with _llm_lock:
        if provider is not None:
            _llm_config["provider"] = provider.strip().lower() or None
        if model is not None:
            _llm_config["model"] = model.strip() or None
        if base_url is not None:
            _llm_config["base_url"] = base_url.strip().rstrip("/") or None
        if clear_history:
            _chat_history.clear()
    return get_llm_status()


def clear_chat_history() -> None:
    with _llm_lock:
        _chat_history.clear()


def _discover_ollama_model(base_url: str, preferred_model: Optional[str] = None) -> Optional[str]:
    """Query Ollama's /api/tags to pick an available local model."""
    if preferred_model:
        return preferred_model
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models") or []
        if not models:
            return None
        # Prefer chat/instruct models over embedding-only models
        for m in models:
            name = str(m.get("name", ""))
            if name and "embed" not in name.lower():
                return name
        return str(models[0].get("name", "")) or None
    except Exception:
        return None


def _discover_openai_compat_model(base_url: str, preferred_model: Optional[str] = None) -> Optional[str]:
    """Query an OpenAI-compatible local server (LM Studio, llama.cpp, vLLM, LocalAI) /models."""
    if preferred_model:
        return preferred_model
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/models", method="GET")
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or []
        if models:
            return str(models[0].get("id", "")) or None
    except Exception:
        pass
    return None


def detect_active_llm() -> Dict[str, Optional[str]]:
    """
    Resolve which LLM backend will be used right now.
    Checks explicit config -> local Ollama -> local OpenAI-compatible servers
    (LM Studio / llama.cpp / custom base URL) -> OpenAI -> Anthropic.
    """
    with _llm_lock:
        cfg_provider = _llm_config["provider"]
        cfg_model = _llm_config["model"]
        cfg_url = _llm_config["base_url"]

    provider = (cfg_provider or os.environ.get("COZMO_LLM_PROVIDER", "")).strip().lower() or "auto"
    model = cfg_model or os.environ.get("COZMO_LLM_MODEL", "").strip() or None
    base_url = (cfg_url or os.environ.get("COZMO_LLM_BASE_URL", "")).strip().rstrip("/") or None

    ollama_url = base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
    ollama_env_model = model or os.environ.get("OLLAMA_MODEL", "").strip() or None

    if provider in ("auto", "ollama"):
        found_ollama = _discover_ollama_model(ollama_url, preferred_model=ollama_env_model)
        if found_ollama:
            return {"provider": "ollama", "model": found_ollama, "base_url": ollama_url}
        if provider == "ollama" and ollama_env_model:
            return {"provider": "ollama", "model": ollama_env_model, "base_url": ollama_url}

    compat_url = base_url or os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/") or None
    if provider in ("auto", "openai_compat", "lmstudio", "llamacpp", "local"):
        candidate_urls = [compat_url] if compat_url else [
            "http://localhost:1234/v1",  # LM Studio default
            "http://localhost:8080/v1",  # llama.cpp server default
        ]
        for url in candidate_urls:
            if not url:
                continue
            found_model = _discover_openai_compat_model(url, preferred_model=model)
            if found_model:
                return {"provider": "openai_compat", "model": found_model, "base_url": url}
        if provider != "auto" and compat_url:
            return {"provider": "openai_compat", "model": model or "local-model", "base_url": compat_url}

    if provider in ("auto", "strata", "mlx", "strata_hand_config"):
        try:
            from cozmo_mcp.brain import model_router

            pref = None if provider == "auto" else provider
            local_backend = model_router.select_backend(
                role="brain", preferred_provider=pref, preferred_model=model, probe=True
            )
            if local_backend:
                return {
                    "provider": "openai_compat",
                    "model": local_backend["model"],
                    "base_url": local_backend["base_url"],
                    "api_key": local_backend.get("api_key"),
                    "source_provider": local_backend["provider"],
                }
        except Exception:
            pass

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if provider in ("auto", "openai") and openai_key:
        return {
            "provider": "openai",
            "model": model or os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            "base_url": "https://api.openai.com/v1",
        }

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if provider in ("auto", "anthropic") and anthropic_key:
        return {
            "provider": "anthropic",
            "model": model or os.environ.get("ANTHROPIC_CHAT_MODEL", "claude-3-5-haiku-latest"),
            "base_url": "https://api.anthropic.com/v1",
        }

    return {"provider": None, "model": None, "base_url": None}


def get_llm_status() -> Dict[str, Any]:
    resolved = detect_active_llm()
    with _llm_lock:
        turns = len(_chat_history) // 2
    return {
        "connected": resolved["provider"] is not None,
        "provider": resolved["provider"],
        "model": resolved["model"],
        "base_url": resolved["base_url"],
        "conversation_turns": turns,
    }


def _extract_mood_and_reply(raw_reply: str) -> Tuple[Optional[str], str]:
    """Parse optional leading [mood] tag or JSON {mood, reply} from an LLM reply."""
    text = (raw_reply or "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    parsed = _parse_llm_action_reply(text)
    if parsed:
        return parsed.get("mood"), parsed.get("reply", text)
    m = re.match(r"^\[([a-zA-Z]+)\]\s*(.+)$", text, flags=re.DOTALL)
    if m:
        mood = m.group(1).lower()
        body = m.group(2).strip()
        return mood, body
    return None, text


def _parse_llm_action_reply(raw_reply: str) -> Optional[Dict[str, Any]]:
    """Parse structured JSON {mood, action, params, reply} from an LLM response."""
    text = (raw_reply or "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        if not isinstance(obj, dict) or "reply" not in obj:
            return None
        return {
            "mood": str(obj.get("mood") or "happy").lower(),
            "action": str(obj.get("action") or "none").lower(),
            "params": obj.get("params") if isinstance(obj.get("params"), dict) else {},
            "reply": str(obj.get("reply") or "").strip(),
        }
    except Exception:
        return None


def _web_search(query: str, timeout: float = 6.0) -> str:
    """Fetch concise live web info (weather via wttr.in, news via Google News RSS, general via DDG/Wikipedia)."""
    import urllib.parse
    import xml.etree.ElementTree as ET

    q = (query or "").strip()
    if not q:
        return ""

    # 1. Fast path for weather queries
    if "weather" in q.lower():
        try:
            m_city = re.search(r"\bweather\s+(?:in|for|at)\s+([a-zA-Z\s,.-]+)", q, flags=re.IGNORECASE)
            loc = urllib.parse.quote(m_city.group(1).strip()) if m_city else ""
            url = f"https://wttr.in/{loc}?format=3"
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                txt = resp.read().decode("utf-8", errors="replace").strip()
            if txt and "Unknown location" not in txt:
                return txt
        except Exception:
            pass

    # 2. Fast path for news/headlines via Google News RSS
    if any(w in q.lower() for w in ("news", "headline", "headlines", "today")):
        try:
            if any(w in q.lower() for w in ("top news", "news today", "headlines today", "latest news")):
                rss_url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
            else:
                rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(q)}&hl=en-US&gl=US&ceid=US:en"
            req = urllib.request.Request(rss_url, headers={"User-Agent": "Cozmo-MCP/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            titles = [
                (item.findtext("title") or "").strip()
                for item in root.findall(".//item")[:3]
                if (item.findtext("title") or "").strip()
            ]
            if titles:
                return " | ".join(titles)[:450]
        except Exception:
            pass

    # 3. DuckDuckGo Instant Answer JSON
    try:
        encoded = urllib.parse.quote_plus(q)
        req = urllib.request.Request(
            f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1",
            headers={"User-Agent": "Cozmo-MCP/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for key in ("AbstractText", "Answer", "Definition"):
            val = str(data.get(key) or "").strip()
            if val:
                return val[:400]
        topics = data.get("RelatedTopics") or []
        snippets = [str(t.get("Text", "")).strip() for t in topics if isinstance(t, dict) and t.get("Text")]
        if snippets:
            return " | ".join(snippets[:2])[:400]
    except Exception:
        pass

    # 4. Wikipedia Opensearch + Summary fallback for general facts
    try:
        encoded = urllib.parse.quote_plus(q)
        req = urllib.request.Request(
            f"https://en.wikipedia.org/w/api.php?action=opensearch&search={encoded}&limit=1&format=json",
            headers={"User-Agent": "Cozmo-MCP/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, list) and len(data) >= 2 and data[1]:
            title = urllib.parse.quote(str(data[1][0]).replace(" ", "_"))
            s_req = urllib.request.Request(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}",
                headers={"User-Agent": "Cozmo-MCP/1.0"},
            )
            with urllib.request.urlopen(s_req, timeout=timeout) as s_resp:
                s_data = json.loads(s_resp.read().decode("utf-8"))
            extract = str(s_data.get("extract") or "").strip()
            if extract:
                return extract[:400]
    except Exception:
        pass

    # 5. General web search fallback for any query via Bing Search RSS
    try:
        encoded = urllib.parse.quote_plus(q)
        req = urllib.request.Request(
            f"https://www.bing.com/search?q={encoded}&format=rss",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        items = []
        for item in root.findall(".//item")[:3]:
            t = (item.findtext("title") or "").strip()
            d = (item.findtext("description") or "").strip()
            if t or d:
                items.append(f"{t}: {d}" if (t and d) else (t or d))
        if items:
            return " | ".join(items)[:450]
    except Exception:
        pass

    return ""


def _execute_llm_action(cli: Optional[pycozmo.Client], action: str, params: Dict[str, Any], speak: bool = True) -> Optional[str]:
    """Execute a robot action requested by the LLM. Returns optional extra info (e.g. vision)."""
    if cli is None or not action or action == "none":
        return None

    print(f"[tool] {action}({json.dumps(params, ensure_ascii=False)})")

    speed = float(params.get("speed") or 60.0)
    duration = float(params.get("duration") or 1.0)
    speed = max(20.0, min(120.0, speed))
    duration = max(0.2, min(3.0, duration))

    if action == "move_forward":
        safety.safe_drive(cli, speed, speed, duration)
    elif action == "move_backward":
        safety.safe_drive(cli, -speed, -speed, duration)
    elif action == "turn_left":
        cli.drive_wheels(lwheel_speed=-speed, rwheel_speed=speed, duration=min(duration, 1.5))
    elif action == "turn_right":
        cli.drive_wheels(lwheel_speed=speed, rwheel_speed=-speed, duration=min(duration, 1.5))
    elif action == "spin":
        cli.drive_wheels(lwheel_speed=80.0, rwheel_speed=-80.0, duration=max(1.2, min(duration, 2.5)))
    elif action == "look_up":
        cli.set_head_angle(0.6)
    elif action == "look_down":
        cli.set_head_angle(-0.35)
    elif action == "raise_lift":
        cli.set_lift_height(1.0)
    elif action == "lower_lift":
        cli.set_lift_height(0.0)
    elif action == "wave":
        gestures.perform_gesture_reaction(cli, "wave", with_sound=speak, with_motion=True)
    elif action == "patrol":
        patrol_desk(cli, speak=False)
    elif action == "look_camera":
        res = look_at_held_object(cli, speak=False)
        return res.get("description")
    elif action == "display_text":
        txt = str(params.get("text") or "HI!").strip()
        display.display_text_on_cozmo(cli, txt)
    elif action == "sleep":
        go_to_sleep(cli, speak=False)
    elif action == "wake":
        wake_up(cli, speak=False)
    elif action == "stop":
        cli.stop_all_motors()
    elif action == "web_search":
        if not is_web_search_enabled():
            return None
        q = str(params.get("query") or params.get("text") or "").strip()
        return _web_search(q)
    return None


def _chat_with_llm(text: str) -> Optional[str]:
    """
    Send conversation turn (with history) to the active local or cloud LLM.
    Supports Ollama, OpenAI-compatible local servers (LM Studio / llama.cpp / vLLM),
    OpenAI, and Anthropic.
    """
    backend = detect_active_llm()
    provider = backend["provider"]
    model = backend["model"]
    base_url = backend["base_url"]
    if not provider or not model:
        return None

    with _llm_lock:
        history = list(_chat_history)

    system_prompt = _LLM_SYSTEM_PROMPT
    if is_web_search_enabled():
        system_prompt += (
            '\nWeb search is ENABLED: you may also use "action": "web_search" '
            'with "params": {"query": "..."} for live weather, news, or facts.'
        )
    try:
        from cozmo_mcp.brain import autonomy

        soul = autonomy.get_memory().get_soul()
        traits = ", ".join(soul.get("personality") or [])
        facts = "; ".join((soul.get("facts") or [])[-5:])
        system_prompt += f"\nYour personality traits: {traits}."
        if facts:
            system_prompt += f"\nThings you remember: {facts}."
    except Exception:
        pass

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": text})

    reply: Optional[str] = None

    if provider == "ollama":
        try:
            payload = json.dumps({
                "model": model,
                "messages": messages,
                "stream": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            reply = (data.get("message") or {}).get("content", "").strip() or None
        except Exception:
            reply = None

    elif provider in ("openai_compat", "openai"):
        try:
            headers = {"Content-Type": "application/json"}
            api_key = backend.get("api_key") or os.environ.get("OPENAI_API_KEY", "").strip()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            elif provider == "openai_compat":
                headers["Authorization"] = "Bearer local"
            payload = json.dumps({
                "model": model,
                "messages": messages,
                "max_tokens": 300,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=payload,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            reply = data["choices"][0]["message"]["content"].strip() or None
        except Exception:
            reply = None

    elif provider == "anthropic":
        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if anthropic_key:
            try:
                non_sys = [m for m in messages if m["role"] != "system"]
                payload = json.dumps({
                    "model": model,
                    "system": _LLM_SYSTEM_PROMPT,
                    "max_tokens": 120,
                    "messages": non_sys,
                }).encode("utf-8")
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages",
                    data=payload,
                    headers={
                        "x-api-key": anthropic_key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                reply = data["content"][0]["text"].strip() or None
            except Exception:
                reply = None

    if reply and "</think>" in reply:
        reply = reply.split("</think>", 1)[-1].strip() or None

    if reply:
        with _llm_lock:
            _chat_history.append({"role": "user", "content": text})
            _chat_history.append({"role": "assistant", "content": reply})

    return reply


def handle_natural_command(
    cli: Optional[pycozmo.Client],
    text: str,
    speak: bool = True,
    wait_speech: bool = False,
) -> Dict[str, Any]:
    """
    Parse a natural spoken/text command and execute the matching Cozmo behavior.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return {"action": "none", "reply": "I didn't catch that."}

    lower = cleaned.lower()

    # 1. Patrol the desk
    if any(k in lower for k in ("patrol", "explore the desk", "guard the desk")):
        if cli is None:
            return {"action": "patrol_desk", "reply": "Not connected to Cozmo."}
        return patrol_desk(cli, speak=speak)

    # 2. Look at what I'm holding
    if any(k in lower for k in ("what i'm holding", "what i am holding", "look at this", "what is this", "look at what")):
        if cli is None:
            return {"action": "look_at_held_object", "reply": "Not connected to Cozmo."}
        return look_at_held_object(cli, speak=speak)

    # 3. Go to sleep / nap
    if any(k in lower for k in ("go to sleep", "sleep", "take a nap", "goodnight", "bedtime")):
        if cli is None:
            return {"action": "go_to_sleep", "reply": "Not connected to Cozmo."}
        return go_to_sleep(cli, speak=speak)

    # 4. Wake up
    if any(k in lower for k in ("wake up", "good morning", "rise and shine")):
        if cli is None:
            return {"action": "wake_up", "reply": "Not connected to Cozmo."}
        return wake_up(cli, speak=speak)

    # 5. Stop
    if re.fullmatch(r"(stop|halt|freeze|stop moving)[!.]?", lower):
        if cli is not None:
            try:
                cli.stop_all_motors()
            except Exception:
                pass
        reply = "Stopping!"
        if speak:
            speak_reply(cli, reply, wait=wait_speech)
        return {"action": "stop", "reply": reply}

    # 6. Display big text: "show <text>" / "display <text>"
    m_disp = re.match(r"^(?:show|display)\s+(.+?)(?:\s+on\s+(?:your\s+)?screen)?[.!]?$", cleaned, flags=re.IGNORECASE)
    if m_disp:
        msg_to_show = m_disp.group(1).strip()
        if cli is not None:
            display.display_text_on_cozmo(cli, msg_to_show)
        reply = f"Showing {msg_to_show} on my screen!"
        if speak:
            speak_reply(cli, reply, wait=wait_speech)
        return {"action": "display_text", "text": msg_to_show, "reply": reply}

    # 7. Wave / greeting
    if any(k in lower for k in ("wave", "say hi", "say hello", "hello cozmo", "hi cozmo")):
        if cli is not None:
            gestures.perform_gesture_reaction(cli, "wave", with_sound=speak, with_motion=True)
        return {"action": "wave", "reply": "Hi there!"}

    # 8. Gesture mode toggle
    if "watch my hands" in lower or "gesture mode" in lower:
        if cli is not None:
            gestures.attach_gesture_watcher(cli)
            gestures.gesture_controller.configure(enabled=True)
        reply = "Watching for your hand gestures!"
        if speak:
            speak_reply(cli, reply, wait=wait_speech)
        return {"action": "enable_gestures", "reply": reply}

    # 9. General conversation (local/cloud LLM with action driving + memory)
    raw_llm_reply = _chat_with_llm(cleaned)
    if raw_llm_reply:
        parsed = _parse_llm_action_reply(raw_llm_reply)
        if parsed:
            mood = parsed["mood"]
            llm_action = parsed["action"]
            params = parsed["params"]
            reply = parsed["reply"]
        else:
            mood, reply = _extract_mood_and_reply(raw_llm_reply)
            llm_action = "none"
            params = {}

        face_expr = mood if (mood and mood in emotes.EXPRESSION_MAP) else "happiness"
        if llm_action == "web_search":
            if not is_web_search_enabled():
                reply = "Web search is disabled. Enable it with --web-search to look things up online."
                llm_action = "none"
            else:
                if cli is not None:
                    try:
                        cli.set_head_angle(0.35)
                        emotes.display_expression_on_cozmo(cli, "confusion", duration=2.0, reset_to_neutral=False)
                    except Exception:
                        pass
                q = str(params.get("query") or params.get("text") or cleaned).strip()
                print(f"[tool] web_search(query={q!r})")
                web_info = _web_search(q)
                print(f"[tool] web_search -> {web_info[:120]!r}")
                if web_info:
                    followup = _chat_with_llm(
                        f"Web search result for '{q}': {web_info}\n"
                        f"Summarize this briefly for the user in 1-2 spoken sentences with action='none' "
                        f"and choose a mood (happy, excited, curious, surprised, sad, angry, confused) that matches the content."
                    )
                    if followup:
                        f_parsed = _parse_llm_action_reply(followup)
                        if f_parsed:
                            reply = f_parsed["reply"]
                            f_mood = f_parsed.get("mood")
                        else:
                            f_mood, reply = _extract_mood_and_reply(followup)
                        if f_mood and f_mood in emotes.EXPRESSION_MAP:
                            face_expr = f_mood
                    else:
                        reply = web_info
                else:
                    reply = "I tried searching the web, but couldn't reach an answer right now."

        if cli is not None:
            try:
                if llm_action != "web_search":
                    extra = _execute_llm_action(cli, llm_action, params, speak=speak)
                    if extra:
                        reply = f"{reply} {extra}".strip()
            except Exception:
                pass

            speech_dur = max(1.8, min(6.0, len(reply.split()) * 0.42)) if reply else 1.8

            def _animate_while_speaking() -> None:
                try:
                    import asyncio

                    try:
                        asyncio.get_running_loop()
                        emotes.display_expression_on_cozmo(cli, face_expr, duration=speech_dur, reset_to_neutral=True)
                    except RuntimeError:
                        asyncio.run(
                            emotes.execute_emote(
                                cli,
                                emotion=face_expr,
                                duration=speech_dur,
                                with_action=(llm_action in ("none", "web_search")),
                                with_sound=False,
                            )
                        )
                except Exception:
                    try:
                        emotes.display_expression_on_cozmo(cli, face_expr, duration=speech_dur, reset_to_neutral=True)
                    except Exception:
                        pass

            # Run OLED emotion + head/lift animation concurrently with speech
            anim_thread = threading.Thread(target=_animate_while_speaking, daemon=True)
            anim_thread.start()
            if speak:
                speak_reply(cli, reply, wait=wait_speech)
            if wait_speech:
                anim_thread.join(timeout=speech_dur + 1.0)
        elif speak:
            speak_reply(cli, reply, wait=wait_speech)
        return {"action": llm_action if llm_action != "none" else "chat", "mood": face_expr, "reply": reply}

    reply = "No local or cloud LLM is running right now. Start Ollama or LM Studio to chat with me!"
    if cli is not None:
        try:
            emotes.display_expression_on_cozmo(cli, "confusion", duration=1.5, reset_to_neutral=True)
        except Exception:
            pass
    if speak:
        speak_reply(cli, reply, wait=False)
    return {"action": "no_llm", "reply": reply}
