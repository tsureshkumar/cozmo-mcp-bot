"""
Big text rendering and OLED display system for Cozmo robot.
Renders crisp, maximally-sized text onto Cozmo's 128x32 OLED face screen
(accounting for its 2:1 physical aspect ratio via a 128x64 virtual canvas).
Automatically chooses between giant single-line static text, balanced multi-line
big text, and smooth big horizontal marquee scrolling for longer messages.
"""

import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import pycozmo

# Cozmo OLED hardware dimensions and aspect-ratio-corrected virtual canvas
DISPLAY_WIDTH = 128
DISPLAY_HEIGHT = 32
VIRTUAL_WIDTH = 128
VIRTUAL_HEIGHT = 64

# Layout padding on the 128x64 virtual canvas
MARGIN_X = 4
MARGIN_Y = 3

# Font size bounds (in 128x64 virtual canvas pixels)
MAX_FONT_SIZE = 84
MIN_STATIC_SINGLE_LINE_SIZE = 24
MIN_STATIC_MULTI_LINE_SIZE = 18
MIN_FORCE_STATIC_SIZE = 10

# Timing defaults
DEFAULT_STATIC_DURATION = 3.0
DEFAULT_SCROLL_SPEED = 90.0  # pixels per second
MIN_SCROLL_SPEED = 15.0
MAX_SCROLL_SPEED = 300.0
BINARY_THRESHOLD = 96

# Max frames allowed in PyCozmo's AnimationQueue
MAX_QUEUE_FRAMES = pycozmo.anim_controller.AnimationQueue.MAXLEN

# Preferred bold sans-serif system fonts across macOS, Linux, and Windows
SYSTEM_BOLD_FONT_CANDIDATES = [
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
    "/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    # Windows
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


@lru_cache(maxsize=1)
def _discover_system_font() -> Optional[str]:
    """Find the first available bold sans-serif system font path."""
    for path in SYSTEM_BOLD_FONT_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


@lru_cache(maxsize=128)
def load_font(size: int, font_path: Optional[str] = None) -> PIL.ImageFont.ImageFont:
    """
    Load a scalable font at the requested size.
    Uses explicit font_path if provided, otherwise prefers a bold system sans-serif font,
    falling back to Pillow's built-in scalable FreeType default font.
    """
    size = max(8, int(size))
    if font_path:
        if not os.path.isfile(font_path):
            raise FileNotFoundError(f"Font file not found: '{font_path}'")
        return PIL.ImageFont.truetype(font_path, size=size)

    sys_font = _discover_system_font()
    if sys_font:
        try:
            return PIL.ImageFont.truetype(sys_font, size=size)
        except OSError:
            pass

    try:
        return PIL.ImageFont.load_default(size=size)
    except TypeError:
        # Fallback for Pillow < 10.1 where load_default() takes no size argument
        return PIL.ImageFont.load_default()


def virtual_to_oled_image(im_virtual: PIL.Image.Image, invert: bool = False) -> PIL.Image.Image:
    """
    Downsample a grayscale virtual-height (64px) canvas to Cozmo's 32px OLED height
    using box averaging (preserving thin horizontal strokes) and convert to 1-bit binary.
    """
    width = im_virtual.size[0]
    if im_virtual.mode != "L":
        im_virtual = im_virtual.convert("L")

    im_32 = im_virtual.resize((width, DISPLAY_HEIGHT), PIL.Image.Resampling.BOX)
    if invert:
        return im_32.point(lambda p: 0 if p >= BINARY_THRESHOLD else 255, mode="1")
    return im_32.point(lambda p: 255 if p >= BINARY_THRESHOLD else 0, mode="1")


def image_to_display_packet(im_oled: PIL.Image.Image) -> pycozmo.protocol_encoder.DisplayImage:
    """Encode a 128x32 binary PIL image into a PyCozmo DisplayImage packet."""
    if im_oled.size != (DISPLAY_WIDTH, DISPLAY_HEIGHT):
        raise ValueError(f"Expected {DISPLAY_WIDTH}x{DISPLAY_HEIGHT} OLED image, got {im_oled.size}")
    if im_oled.mode != "1":
        im_oled = im_oled.convert("1")
    encoder = pycozmo.image_encoder.ImageEncoder(im_oled)
    buf = bytes(encoder.encode())
    return pycozmo.protocol_encoder.DisplayImage(image=buf)


def _measure_line(
    draw: PIL.ImageDraw.ImageDraw,
    line: str,
    font: PIL.ImageFont.ImageFont,
) -> Tuple[int, int, int, int]:
    """Return tight ink bounding box (left, top, right, bottom) for a single line."""
    bbox = draw.textbbox((0, 0), line, font=font)
    return int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])


def _measure_lines(
    draw: PIL.ImageDraw.ImageDraw,
    lines: List[str],
    font: PIL.ImageFont.ImageFont,
    font_size: int,
) -> Tuple[int, int, List[Tuple[int, int, int, int]], int]:
    """
    Measure a block of lines.
    Returns (max_width, total_height, per_line_bboxes, line_spacing).
    """
    line_spacing = max(4, int(round(font_size * 0.16)))
    bboxes: List[Tuple[int, int, int, int]] = []
    max_w = 0
    total_h = 0

    for i, line in enumerate(lines):
        # Use a space placeholder for blank lines so spacing is preserved
        sample = line if line.strip() else " "
        bbox = _measure_line(draw, sample, font)
        w = max(0, bbox[2] - bbox[0])
        h = max(1, bbox[3] - bbox[1])
        bboxes.append(bbox)
        if w > max_w:
            max_w = w
        total_h += h
        if i > 0:
            total_h += line_spacing

    return max_w, total_h, bboxes, line_spacing


def _find_max_font_size(
    lines: List[str],
    max_w: int,
    max_h: int,
    min_size: int = MIN_FORCE_STATIC_SIZE,
    max_size: int = MAX_FONT_SIZE,
    font_path: Optional[str] = None,
) -> Optional[int]:
    """
    Binary-search for the largest font size in [min_size, max_size] where `lines`
    fit within (max_w, max_h) on the virtual canvas. Returns None if even min_size doesn't fit.
    """
    scratch = PIL.Image.new("L", (1, 1), 0)
    draw = PIL.ImageDraw.Draw(scratch)

    lo, hi = min_size, max_size
    best: Optional[int] = None

    while lo <= hi:
        mid = (lo + hi) // 2
        font = load_font(mid, font_path=font_path)
        w, h, _, _ = _measure_lines(draw, lines, font, mid)
        if w <= max_w and h <= max_h:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return best


def _find_max_height_font_size(
    text: str,
    max_h: int,
    min_size: int = MIN_FORCE_STATIC_SIZE,
    max_size: int = MAX_FONT_SIZE,
    font_path: Optional[str] = None,
) -> int:
    """
    Binary-search for the largest font size where single-line `text` ink height <= max_h.
    Used to make scrolling marquee text as tall and readable as possible.
    """
    scratch = PIL.Image.new("L", (1, 1), 0)
    draw = PIL.ImageDraw.Draw(scratch)

    lo, hi = min_size, max_size
    best = min_size

    while lo <= hi:
        mid = (lo + hi) // 2
        font = load_font(mid, font_path=font_path)
        bbox = _measure_line(draw, text, font)
        h = max(1, bbox[3] - bbox[1])
        if h <= max_h:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return best


def _split_into_two_lines(text: str) -> Optional[List[str]]:
    """
    Split a single-line string at the space that best balances the two line lengths.
    Returns None if the text has no spaces.
    """
    words = text.split()
    if len(words) < 2:
        return None

    best_split: Optional[List[str]] = None
    best_score = float("inf")

    for i in range(1, len(words)):
        left = " ".join(words[:i])
        right = " ".join(words[i:])
        score = max(len(left), len(right))
        if score < best_score:
            best_score = score
            best_split = [left, right]

    return best_split


def _wrap_text_for_static(text: str, max_lines: int = 3) -> List[str]:
    """
    Wrap text into up to `max_lines` balanced lines for forced static mode.
    Falls back to character slicing if a single word is very long.
    """
    if "\n" in text:
        return [line.strip() for line in text.splitlines() if line.strip()]

    words = text.split()
    if len(words) <= 1:
        # Single long token: split evenly across 2 lines if very long
        if len(text) > 12:
            mid = (len(text) + 1) // 2
            return [text[:mid], text[mid:]]
        return [text]

    if max_lines == 2 or len(words) == 2:
        two = _split_into_two_lines(text)
        return two if two else [text]

    # Greedy balanced wrapping into target line count
    target_len = max(1, len(text) / max_lines)
    lines: List[str] = []
    current: List[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if current and len(candidate) > target_len and len(lines) < max_lines - 1:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def render_static_text_image(
    lines: List[str],
    font_size: int,
    invert: bool = False,
    font_path: Optional[str] = None,
) -> PIL.Image.Image:
    """
    Render one or more lines of text centered on the 128x64 virtual canvas
    and convert to Cozmo's 128x32 binary OLED image format.
    """
    im_virtual = PIL.Image.new("L", (VIRTUAL_WIDTH, VIRTUAL_HEIGHT), 0)
    draw = PIL.ImageDraw.Draw(im_virtual)
    font = load_font(font_size, font_path=font_path)

    _, total_h, bboxes, line_spacing = _measure_lines(draw, lines, font, font_size)

    y_cursor = (VIRTUAL_HEIGHT - total_h) / 2.0
    for line, bbox in zip(lines, bboxes):
        w = max(0, bbox[2] - bbox[0])
        h = max(1, bbox[3] - bbox[1])
        x = (VIRTUAL_WIDTH - w) / 2.0 - bbox[0]
        y = y_cursor - bbox[1]
        if line.strip():
            draw.text((x, y), line, fill=255, font=font)
        y_cursor += h + line_spacing

    return virtual_to_oled_image(im_virtual, invert=invert)


def render_scroll_frames(
    text: str,
    font_size: Optional[int] = None,
    scroll_speed: float = DEFAULT_SCROLL_SPEED,
    duration: Optional[float] = None,
    invert: bool = False,
    font_path: Optional[str] = None,
) -> Tuple[List[PIL.Image.Image], Dict[str, Any]]:
    """
    Render a smooth, big horizontal scrolling marquee of `text` as a list of
    128x32 binary PIL images at Cozmo's frame rate (30 fps).
    """
    banner_text = "   ".join(line.strip() for line in text.splitlines() if line.strip())
    usable_h = VIRTUAL_HEIGHT - 2 * MARGIN_Y

    if font_size is not None:
        chosen_size = max(MIN_FORCE_STATIC_SIZE, min(MAX_FONT_SIZE, int(font_size)))
    else:
        chosen_size = _find_max_height_font_size(
            banner_text,
            max_h=usable_h,
            min_size=MIN_STATIC_MULTI_LINE_SIZE,
            max_size=MAX_FONT_SIZE,
            font_path=font_path,
        )

    font = load_font(chosen_size, font_path=font_path)
    scratch = PIL.Image.new("L", (1, 1), 0)
    draw_measure = PIL.ImageDraw.Draw(scratch)
    bbox = _measure_line(draw_measure, banner_text, font)
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])

    # Render full banner strip once at 64px virtual height, then convert to 32px binary OLED strip
    pad_x = 2
    strip_w = text_w + 2 * pad_x
    strip_virtual = PIL.Image.new("L", (strip_w, VIRTUAL_HEIGHT), 0)
    draw_strip = PIL.ImageDraw.Draw(strip_virtual)
    draw_x = pad_x - bbox[0]
    draw_y = (VIRTUAL_HEIGHT - text_h) / 2.0 - bbox[1]
    draw_strip.text((draw_x, draw_y), banner_text, fill=255, font=font)
    strip_oled = virtual_to_oled_image(strip_virtual, invert=invert)

    speed = max(MIN_SCROLL_SPEED, min(MAX_SCROLL_SPEED, float(scroll_speed)))
    frame_rate = pycozmo.robot.FRAME_RATE  # 30 fps

    # Distance for one full pass from right edge (x = 128) to off left edge (x = -strip_w)
    single_pass_dist = DISPLAY_WIDTH + strip_w
    natural_pass_duration = single_pass_dist / speed

    if duration is None:
        actual_duration = natural_pass_duration
        loop_gap = 0
        effective_speed = speed
    else:
        actual_duration = max(0.3, float(duration))
        if actual_duration <= natural_pass_duration:
            # Fit one full readable pass into the requested duration
            effective_speed = single_pass_dist / actual_duration
            loop_gap = 0
        else:
            # Loop cleanly with a gap between repetitions at the requested scroll speed
            effective_speed = speed
            loop_gap = DISPLAY_WIDTH // 2

    num_frames = max(1, int(round(actual_duration * frame_rate)))
    truncated = False
    if num_frames > MAX_QUEUE_FRAMES:
        num_frames = MAX_QUEUE_FRAMES
        actual_duration = num_frames / float(frame_rate)
        truncated = True

    bg_color = 1 if invert else 0
    cycle_dist = strip_w + (loop_gap if loop_gap > 0 else DISPLAY_WIDTH)

    frames: List[PIL.Image.Image] = []
    for i in range(num_frames):
        offset = i * (effective_speed / float(frame_rate))
        frame = PIL.Image.new("1", (DISPLAY_WIDTH, DISPLAY_HEIGHT), bg_color)

        if loop_gap > 0:
            # Draw current and next repetition if visible in the 128px viewport
            first_x = int(round(DISPLAY_WIDTH - (offset % cycle_dist)))
            x_positions = [first_x, first_x - cycle_dist, first_x + cycle_dist]
        else:
            x_positions = [int(round(DISPLAY_WIDTH - offset))]

        for x_pos in x_positions:
            if x_pos >= DISPLAY_WIDTH or x_pos + strip_w <= 0:
                continue
            src_x0 = max(0, -x_pos)
            src_x1 = min(strip_w, DISPLAY_WIDTH - x_pos)
            dst_x = max(0, x_pos)
            if src_x1 > src_x0:
                crop = strip_oled.crop((src_x0, 0, src_x1, DISPLAY_HEIGHT))
                frame.paste(crop, (dst_x, 0))

        frames.append(frame)

    info: Dict[str, Any] = {
        "mode_used": "scroll",
        "font_size": chosen_size,
        "lines": [banner_text],
        "num_frames": len(frames),
        "duration": round(len(frames) / float(frame_rate), 2),
        "scroll_speed": round(effective_speed, 1),
        "truncated": truncated,
    }
    return frames, info


def _choose_layout(
    text: str,
    mode: str = "auto",
    font_size: Optional[int] = None,
    font_path: Optional[str] = None,
) -> Tuple[str, List[str], Optional[int]]:
    """
    Decide between 'static' and 'scroll' rendering, target lines, and optimal font size.
    """
    normalized_mode = mode.lower().strip()
    if normalized_mode == "fit":
        normalized_mode = "static"
    elif normalized_mode == "marquee":
        normalized_mode = "scroll"

    if normalized_mode not in ("auto", "static", "scroll"):
        raise ValueError(f"Unknown display mode '{mode}'. Choose from: 'auto', 'static', 'scroll'.")

    usable_w = VIRTUAL_WIDTH - 2 * MARGIN_X
    usable_h = VIRTUAL_HEIGHT - 2 * MARGIN_Y

    if normalized_mode == "scroll":
        return "scroll", [text], font_size

    explicit_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not explicit_lines:
        raise ValueError("Text to display cannot be empty.")

    # If user explicitly supplied a font_size
    if font_size is not None:
        clamped = max(MIN_FORCE_STATIC_SIZE, min(MAX_FONT_SIZE, int(font_size)))
        if normalized_mode == "static":
            return "static", explicit_lines, clamped

        # In 'auto' mode with explicit font_size: check if it fits static, otherwise scroll
        scratch = PIL.Image.new("L", (1, 1), 0)
        draw = PIL.ImageDraw.Draw(scratch)
        font = load_font(clamped, font_path=font_path)
        w, h, _, _ = _measure_lines(draw, explicit_lines, font, clamped)
        if w <= usable_w and h <= usable_h:
            return "static", explicit_lines, clamped
        if len(explicit_lines) == 1:
            two_lines = _split_into_two_lines(explicit_lines[0])
            if two_lines:
                w2, h2, _, _ = _measure_lines(draw, two_lines, font, clamped)
                if w2 <= usable_w and h2 <= usable_h:
                    return "static", two_lines, clamped
        return "scroll", [text], clamped

    # Auto-sizing without explicit font_size
    if len(explicit_lines) > 1:
        min_sz = MIN_STATIC_MULTI_LINE_SIZE if normalized_mode == "auto" else MIN_FORCE_STATIC_SIZE
        best = _find_max_font_size(explicit_lines, usable_w, usable_h, min_size=min_sz, font_path=font_path)
        if best is not None:
            return "static", explicit_lines, best
        if normalized_mode == "auto":
            return "scroll", [text], None
        return "static", explicit_lines, MIN_FORCE_STATIC_SIZE

    single_line = explicit_lines[0]

    # 1. Try giant single-line static text
    best_single = _find_max_font_size(
        [single_line],
        usable_w,
        usable_h,
        min_size=MIN_STATIC_SINGLE_LINE_SIZE,
        font_path=font_path,
    )
    if best_single is not None:
        return "static", [single_line], best_single

    # 2. Try balanced 2-line big static text (only split at spaces in auto mode)
    two_lines = _split_into_two_lines(single_line)
    if two_lines:
        min_two = MIN_STATIC_MULTI_LINE_SIZE if normalized_mode == "auto" else MIN_FORCE_STATIC_SIZE
        best_two = _find_max_font_size(
            two_lines,
            usable_w,
            usable_h,
            min_size=min_two,
            font_path=font_path,
        )
        if best_two is not None:
            return "static", two_lines, best_two

    # 3. In auto mode, switch to big scrolling marquee so text stays huge and readable!
    if normalized_mode == "auto":
        return "scroll", [single_line], None

    # 4. Forced static mode: try wrapping into up to 3 lines and shrinking down to MIN_FORCE_STATIC_SIZE
    best_choice: Tuple[int, List[str]] = (MIN_FORCE_STATIC_SIZE, [single_line])
    for max_lines in (1, 2, 3):
        candidate_lines = [single_line] if max_lines == 1 else _wrap_text_for_static(single_line, max_lines=max_lines)
        sz = _find_max_font_size(
            candidate_lines,
            usable_w,
            usable_h,
            min_size=MIN_FORCE_STATIC_SIZE,
            font_path=font_path,
        )
        if sz is not None and sz >= best_choice[0]:
            best_choice = (sz, candidate_lines)

    return "static", best_choice[1], best_choice[0]


def generate_text_packets(
    text: str,
    duration: Optional[float] = None,
    mode: str = "auto",
    font_size: Optional[int] = None,
    invert: bool = False,
    scroll_speed: float = DEFAULT_SCROLL_SPEED,
    font_path: Optional[str] = None,
) -> Tuple[List[pycozmo.protocol_encoder.DisplayImage], Dict[str, Any]]:
    """
    Generate Cozmo DisplayImage packets to show `text` big on Cozmo's OLED face screen.

    :param text: Text to display (cannot be empty)
    :param duration: Duration in seconds. Defaults to 3.0s for static text; for scrolling text,
                     None automatically calculates duration for one complete scroll pass.
    :param mode: 'auto' (default: giant static or auto-scroll if long), 'static', or 'scroll'
    :param font_size: Optional explicit font size (10-84 on 128x64 virtual canvas)
    :param invert: If True, renders dark text on a lit background
    :param scroll_speed: Horizontal scroll speed in pixels/second (default 90.0)
    :param font_path: Optional path to a custom TTF/OTF/TTC font file
    :return: (list of DisplayImage packets, metadata dict)
    """
    cleaned = text.strip() if text else ""
    if not cleaned:
        raise ValueError("Text to display cannot be empty.")

    chosen_mode, lines, chosen_size = _choose_layout(
        text=cleaned,
        mode=mode,
        font_size=font_size,
        font_path=font_path,
    )

    frame_rate = pycozmo.robot.FRAME_RATE  # 30 fps

    if chosen_mode == "scroll":
        frames, info = render_scroll_frames(
            text=cleaned,
            font_size=chosen_size,
            scroll_speed=scroll_speed,
            duration=duration,
            invert=invert,
            font_path=font_path,
        )
        packets = [image_to_display_packet(frame) for frame in frames]
        return packets, info

    # Static big text
    actual_duration = DEFAULT_STATIC_DURATION if duration is None else max(0.1, float(duration))
    num_frames = max(1, int(round(actual_duration * frame_rate)))
    truncated = False
    if num_frames > MAX_QUEUE_FRAMES:
        num_frames = MAX_QUEUE_FRAMES
        actual_duration = num_frames / float(frame_rate)
        truncated = True

    final_size = chosen_size if chosen_size is not None else MIN_FORCE_STATIC_SIZE
    im_oled = render_static_text_image(
        lines=lines,
        font_size=final_size,
        invert=invert,
        font_path=font_path,
    )
    pkt = image_to_display_packet(im_oled)
    packets = [pkt] * num_frames

    info = {
        "mode_used": "static",
        "font_size": final_size,
        "lines": lines,
        "num_frames": num_frames,
        "duration": round(num_frames / float(frame_rate), 2),
        "truncated": truncated,
    }
    return packets, info


def display_text_on_cozmo(
    cli: pycozmo.Client,
    text: str,
    duration: Optional[float] = None,
    mode: str = "auto",
    font_size: Optional[int] = None,
    invert: bool = False,
    scroll_speed: float = DEFAULT_SCROLL_SPEED,
    reset_to_neutral: bool = True,
    font_path: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Render and queue big text onto Cozmo's OLED face display.

    When reset_to_neutral=True, Cozmo automatically resumes its procedural eyes once
    the text finishes displaying. When reset_to_neutral=False, the final text frame
    remains visible on Cozmo's OLED screen until another display or expression command.
    """
    packets, info = generate_text_packets(
        text=text,
        duration=duration,
        mode=mode,
        font_size=font_size,
        invert=invert,
        scroll_speed=scroll_speed,
        font_path=font_path,
    )

    if hasattr(cli, "enable_procedural_face"):
        cli.enable_procedural_face(bool(reset_to_neutral))

    with cli.anim_controller.queue.lock:
        cli.anim_controller.queue.image_queue.extend(packets)

    mode_desc = f"scrolling at {info['scroll_speed']}px/s" if info["mode_used"] == "scroll" else "static"
    hold_desc = "" if reset_to_neutral else ", holding on screen"
    msg = (
        f"Displaying \"{text.strip()}\" on Cozmo's OLED "
        f"({mode_desc}, font_size={info['font_size']}, {info['num_frames']} frames, ~{info['duration']:.1f}s{hold_desc})"
    )
    return msg, info


def clear_display_on_cozmo(cli: pycozmo.Client, restore_face: bool = True) -> str:
    """
    Clear queued text/images from Cozmo's OLED display.
    If restore_face=True, immediately restores Cozmo's animated eyes.
    If restore_face=False, leaves the OLED screen blank.
    """
    with cli.anim_controller.queue.lock:
        cli.anim_controller.queue.image_queue.clear()

    if restore_face:
        if hasattr(cli, "enable_procedural_face"):
            cli.enable_procedural_face(True)
        return "Cleared Cozmo's OLED display and restored normal face"

    if hasattr(cli, "enable_procedural_face"):
        cli.enable_procedural_face(False)
    if hasattr(cli, "clear_screen"):
        cli.clear_screen()
    return "Cleared Cozmo's OLED display to blank"
