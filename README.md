# Cozmo-MCP

An autonomous, [GrowBot](https://growbot.dev/)-inspired AI creature and [FastMCP](https://github.com/jlowin/fastmcp) server for the **original / older Anki Cozmo (Cozmo 1.0)** robot, built on [PyCozmo](https://github.com/zayfod/pycozmo) and managed with [`uv`](https://docs.astral.sh/uv/).

> **Hardware Compatibility:** Designed specifically for the **older Anki Cozmo / Cozmo 1.0** (monochrome 128×32 OLED screen, direct Wi-Fi AP connection via PyCozmo — no mobile app bridge required). It is **not** compatible with Cozmo 2.0 or Vector.

Cozmo can run **standalone** as a hands-free, self-directed desk companion powered by local LLMs/VLMs (**Strata**, **Ollama**, **MLX**), or as an **MCP server** controlled by clients like Claude Desktop or Cursor.

---

## Quick Start (`uv`)

```bash
# 1. Install core + hands-free voice dependencies
uv sync --extra voice

# 2. Configure your local Strata / Ollama / MLX endpoints
cp models.example.json models.json

# 3. Run standalone GrowBot-style autonomy + hands-free speaking
uv run cozmo-autonomy --provider strata --use-computer-speaker --handsfree --web-search
```

Other modes:
```bash
# Autonomous Pet mode (hands-free desk pet with switchable personalities)
uv run cozmo-pet --persona cat --use-computer-speaker

# Inspect & summarize learned memories (offline or with --llm)
uv run cozmo-memory --persona cat --llm

# Interactive text/voice chat only
uv run cozmo-chat --use-computer-speaker --llm-provider strata

# MCP server for Claude Desktop / Cursor
uv run cozmo-mcp --audio-output computer

# Run unit tests
uv run pytest
```

---

## Architecture & Project Layout

```text
src/cozmo_mcp/
├── server.py               # Generic FastMCP server bootstrap & CLI config (cozmo-mcp)
├── cozmo.py                # Cozmo connection, lifecycle & MCP tool registrations
├── cli/
│   ├── autonomy.py         # Standalone autonomous + hands-free runner (cozmo-autonomy)
│   ├── pet.py              # Autonomous desk-pet daemon (cozmo-pet) with Wi-Fi & charger handling
│   ├── memory.py           # Memory & learning report CLI (cozmo-memory)
│   └── voice_chat.py       # Interactive text/voice chat runner (cozmo-chat)
├── brain/
│   ├── model_router.py     # Local-first LLM & VLM router driven by models.json (llama_cpp, ollama, strata, mlx)
│   ├── memory.py           # Persistent soul.json, episodes.jsonl, visual_memory.json, reflexes.json
│   ├── autonomy.py         # Drives (curiosity/energy/social/boredom), fast reflexes, VLM loop, dreaming
│   ├── cat_pet.py          # Multi-persona autonomous pet brain (5s camera stream, varied pacing, actions)
│   └── conversation.py     # Natural command & LLM action execution + optional web search
└── robot/
    ├── safety.py           # CliffGuard edge detection, auto-backup & turn recovery
    ├── pet.py              # Pickup/lift reactions (playful, cuddly, shy, grumpy, cat)
    ├── gestures.py         # Camera-based hand gesture recognition (wave, swipes, palm, fist)
    ├── emotes.py           # 25 procedural OLED expressions + battery icon overlay + choreography
    ├── display.py          # Auto-sizing & marquee text on Cozmo's 128x32 OLED screen
    ├── voice.py            # Cozmo TTS, WAV playback, computer/robot audio routing, voice cloning
    └── speech_input.py     # Mic capture (sounddevice/ffmpeg) + Whisper STT + hands-free VAD
    └── wifi.py             # Cozmo Wi-Fi AP discovery & auto-reconnect
scripts/                    # Hardware diagnostic scripts (cozmotest, gesturetest, sensortest, soundtest)
tests/                      # Unit test suite
```

---

## Key Capabilities

- **Autonomous Pet Mode (`cozmo-pet` & `cozmo-memory`):**
  - **Switchable Personalities with Isolated Memory:** Choose `--persona {cat,playful,cuddly,shy,grumpy,explorer}` (each stores its own `soul.json`, `episodes.jsonl`, `visual_memory.json`, and `reflexes.json` under `~/.cozmo_mcp/memory/<persona>`).
  - **5-Second Live Camera Stream:** Periodically samples sequential frames from Cozmo's live `EvtNewRawCameraImage` stream so VLMs (`llama_cpp` / `ollama`) perceive motion and temporal context, with lightweight motion checks in between.
  - **Desk Safety & Edge Recovery:** Firmware `EnableStopOnCliff` + `CliffGuard` stops at edges, backs away, and turns left/right to steer clear; actions balance forward and backward movement.
  - **OLED Battery Indicator & Charger Auto-Sleep:** Displays a compact battery level icon in the top-right corner of Cozmo's 128×32 OLED; when placed on the charger, `cozmo-pet` consolidates memories (`dream()`), disconnects cleanly, and waits until Cozmo returns off-charger.
  - **Organic Pacing & Anti-Repeat:** Varies tick intervals by mood/action and avoids repeating the same action back-to-back.
  - **Memory Summary CLI (`cozmo-memory`):** Prints offline reports of traits, learned action scores, world facts, visual memories, and recent episodes (`--persona <name>`), with optional `--llm` narrative synthesis.

- **GrowBot-Style Autonomy (`cozmo-autonomy`):**
  - **Fast Non-LLM Reflexes:** Instant reactions to `cliff_detected`, `picked_up`, `low_battery`, and custom rules in `~/.cozmo_mcp/memory/reflexes.json`.
  - **Local Brain & Vision (`models.json`):** Routes reasoning to `strata` / `ollama` / `mlx` and camera perception to local VLMs (e.g. `qwen3-vl:8b`, `Qwen3.5-4B-MLX-4bit`).
  - **Persistent Memory & Dreaming:** Saves experiences (`episodes.jsonl`), recognized objects/scenes (`visual_memory.json`), and distills them into `soul.json` during rest or on `dream` / `quit`.
  - **Hands-Free Continuous Speaking (`--handsfree`):** Streaming RMS voice activity detection with backpack LED indicators (**Blue** = listening, **Amber** = hearing/thinking, **Green** = speaking) and echo-free turn-taking.
  - **Optional Web Search (`--web-search`):** Live weather (`wttr.in`), news (Google News RSS), facts (DuckDuckGo / Wikipedia), and general web queries (Bing RSS).

- **MCP Server Tools (`cozmo-mcp`):**
  - **Locomotion & Sensors:** `connect_to_cozmo`, `disconnect_cozmo`, `move_wheels`, `move_forward`, `turn_in_place`, `set_head_angle`, `set_lift_height`, `stop_all_motors`, `read_sensors`, `capture_image`, `set_camera`, `set_backpack_lights`, `execute_movement_sequence`.
  - **Safety, Pet & Gestures:** `set_cliff_protection`, `get_cliff_status`, `set_pet_mode`, `get_pet_mode`, `set_gesture_mode`, `get_gesture_status`, `detect_hand_gesture`.
  - **Expression & Voice:** `emote`, `set_expression`, `get_available_emotions`, `display_text`, `clear_display`, `say_text`, `speak`, `play_audio`, `set_volume`, `set_audio_output`, `get_audio_output`, `set_voice_clone_reference`.
  - **Conversation & Autonomy:** `listen_to_user`, `voice_command`, `listen_and_respond`, `patrol_desk`, `go_to_sleep`, `wake_up`, `set_llm_config`, `get_llm_status`, `start_conversation`, `cozmo_respond`, `start_autonomy`, `stop_autonomy`, `get_autonomy_status`, `trigger_dream`, `get_creature_memory`, `add_reflex`, `list_reflexes`.

---

## Configuration Flags

Both `cozmo-mcp` and `cozmo-autonomy` accept CLI flags:
- `--use-computer-speaker` / `--audio-output {cozmo,computer,both}`
- `--provider` / `--llm-provider` (`llama_cpp`, `strata`, `ollama`, `mlx`, `openai`, `anthropic`)
- `--vision-provider` / `--vision-model`
- `--persona {cat,playful,cuddly,shy,grumpy,explorer}` (`cozmo-pet` & `cozmo-memory`)
- `--duration-mins` / `--interval` / `--memory-dir` (`cozmo-pet`)
- `--handsfree` (continuous VAD mic listening)
- `--web-search` (opt-in live web search; or `COZMO_WEB_SEARCH=true`)
- `--pet-personality {playful,cuddly,shy,grumpy,cat}`
- `--no-cliff-protection` / `--no-cliff-backup`
