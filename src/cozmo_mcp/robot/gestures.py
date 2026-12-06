"""
Hand gesture recognition and reaction system for Cozmo robot.
Processes Cozmo's camera stream (EvtNewRawCameraImage) using pure NumPy + Pillow
(no heavy ML dependencies required) to recognize motion and hand-pose gestures:
  - wave: side-to-side hand waving -> happy greeting + lift wave
  - swipe_left / swipe_right: horizontal hand sweep -> turn toward swipe
  - swipe_up / swipe_down: vertical hand sweep -> raise or lower lift & head
  - open_palm: steady open hand (stop / high-five) -> stop motors + cheerful reaction
  - fist: compact closed hand -> playful bump/rev reaction
"""

import os
import tempfile
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import PIL.Image

from cozmo_mcp.robot import emotes
from cozmo_mcp.robot import safety
from cozmo_mcp.robot import voice

SUPPORTED_GESTURES = (
    "wave",
    "swipe_left",
    "swipe_right",
    "swipe_up",
    "swipe_down",
    "open_palm",
    "fist",
)

_TRUTHY_VALUES = {"1", "true", "yes", "on"}
_FALSY_VALUES = {"0", "false", "no", "off"}

# Downsampled analysis resolution (fast in NumPy, preserves hand shape)
ANALYSIS_WIDTH = 160
ANALYSIS_HEIGHT = 120

# Motion detection thresholds (in normalized [0..1] frame coordinates)
MOTION_PIXEL_DIFF_THRESHOLD = 24.0
MIN_MOTION_PIXELS = 45
MIN_MOTION_RATIO = 0.0025
MAX_MOTION_RATIO = 0.75  # Ignore full-frame camera shake / lighting flash
SWIPE_MIN_DISPLACEMENT = 0.22
WAVE_MIN_STEP_DELTA = 0.055
WAVE_MIN_REVERSALS = 2
WAVE_MIN_SPAN = 0.14

# Static hand pose thresholds
MIN_SKIN_RATIO = 0.04
MAX_SKIN_RATIO = 0.65
STATIC_MOTION_CEILING = 0.06


def _default_gesture_enabled_from_env() -> bool:
    val = os.environ.get("COZMO_GESTURE_MODE", "").strip().lower()
    if val in _TRUTHY_VALUES:
        return True
    if val in _FALSY_VALUES:
        return False
    return False


def _speak_gesture_phrase(cli: pycozmo.Client if False else Any, phrase: str, pitch: float = 1.2) -> None:
    """Synthesize and play a robotic reaction phrase via voice.play_audio (respects routing)."""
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


def _show_gesture_face(cli: Any, expression_name: str, duration: float = 1.6) -> None:
    """Safely queue a facial expression on Cozmo's OLED."""
    try:
        emotes.display_expression_on_cozmo(
            cli=cli,
            expression_name=expression_name,
            duration=duration,
            transition=True,
            reset_to_neutral=True,
        )
    except Exception:
        pass


def _image_to_rgb_array(image: PIL.Image.Image) -> np.ndarray:
    """Resize a PIL camera image to ANALYSIS_WIDTH x ANALYSIS_HEIGHT RGB uint8 array."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    if image.size != (ANALYSIS_WIDTH, ANALYSIS_HEIGHT):
        image = image.resize((ANALYSIS_WIDTH, ANALYSIS_HEIGHT), PIL.Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def _skin_mask_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """
    Compute a boolean mask of skin-toned pixels in YCbCr color space.
    Works across a wide range of skin tones under normal indoor lighting.
    """
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

    return (y > 45.0) & (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 178.0)


def _count_finger_peaks(mask: np.ndarray) -> Tuple[int, float]:
    """
    Estimate finger count and solidity from the upper silhouette of a hand mask.
    Returns (peak_count, solidity_ratio).
    """
    ys, xs = np.where(mask)
    if len(xs) < 60:
        return 0, 0.0

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = y1 - y0 + 1
    w = x1 - x0 + 1
    if h < 16 or w < 12:
        return 0, 0.0

    sub = mask[y0 : y1 + 1, x0 : x1 + 1]
    bbox_area = float(h * w)
    solidity = float(sub.sum()) / bbox_area

    # Measure top-most foreground pixel per column (lower y = higher in image)
    has_col = sub.any(axis=0)
    top_y = np.where(has_col, np.argmax(sub, axis=0), h)
    # Height profile from bottom of bounding box (higher value = taller finger tip)
    profile = (h - top_y).astype(np.float32)

    # Smooth profile slightly with a 3-tap box filter to suppress 1px noise
    if len(profile) >= 5:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        profile = np.convolve(profile, kernel, mode="same")

    # Count distinct local maxima in the upper 45% of the hand bounding box
    min_peak_height = h * 0.58
    min_prominence = max(3.0, h * 0.10)
    peaks: List[int] = []
    min_sep = max(3, w // 14)

    for col in range(1, len(profile) - 1):
        val = profile[col]
        if val < min_peak_height:
            continue
        if val >= profile[col - 1] and val >= profile[col + 1]:
            # Check local valley on left and right within a small window
            left_min = float(profile[max(0, col - min_sep) : col].min())
            right_min = float(profile[col + 1 : min(len(profile), col + min_sep + 1)].min())
            if (val - left_min >= min_prominence) and (val - right_min >= min_prominence):
                if not peaks or (col - peaks[-1] >= min_sep):
                    peaks.append(col)

    return len(peaks), solidity


def classify_static_hand_pose(rgb: np.ndarray) -> Optional[str]:
    """
    Classify a steady hand pose ('open_palm' or 'fist') from a single RGB frame.
    Returns None if no clear hand pose is present.
    """
    mask = _skin_mask_ycbcr(rgb)
    ratio = float(mask.mean())
    if ratio < MIN_SKIN_RATIO or ratio > MAX_SKIN_RATIO:
        return None

    peaks, solidity = _count_finger_peaks(mask)
    if peaks >= 4 and solidity <= 0.90:
        return "open_palm"
    if peaks <= 1 and solidity >= 0.58:
        return "fist"
    return None


class GestureDetector:
    """
    Stateful hand-gesture recognizer operating on a stream of Cozmo camera frames.
    Combines temporal motion-centroid tracking (wave, swipes) with steady-pose
    hand classification (open_palm, fist).
    """

    def __init__(self, history_seconds: float = 1.6):
        self.history_seconds = float(history_seconds)
        self._prev_gray: Optional[np.ndarray] = None
        # Each entry: (timestamp, cx_norm, cy_norm, motion_ratio)
        self._motion_history: Deque[Tuple[float, float, float, float]] = deque(maxlen=40)
        self._pose_history: Deque[Optional[str]] = deque(maxlen=4)

    def reset(self) -> None:
        self._prev_gray = None
        self._motion_history.clear()
        self._pose_history.clear()

    def process_frame(
        self,
        image: PIL.Image.Image,
        timestamp: Optional[float] = None,
    ) -> Optional[str]:
        """
        Process one camera frame and return a detected gesture name, or None.
        """
        ts = time.monotonic() if timestamp is None else float(timestamp)
        rgb = _image_to_rgb_array(image)
        gray = (
            0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        ).astype(np.float32)

        motion_ratio = 0.0
        if self._prev_gray is not None:
            diff = np.abs(gray - self._prev_gray)
            motion_mask = diff > MOTION_PIXEL_DIFF_THRESHOLD
            motion_count = int(motion_mask.sum())
            motion_ratio = motion_count / float(ANALYSIS_WIDTH * ANALYSIS_HEIGHT)

            if motion_count >= MIN_MOTION_PIXELS and MIN_MOTION_RATIO <= motion_ratio <= MAX_MOTION_RATIO:
                ys, xs = np.where(motion_mask)
                cx = float(xs.mean()) / float(ANALYSIS_WIDTH)
                cy = float(ys.mean()) / float(ANALYSIS_HEIGHT)
                self._motion_history.append((ts, cx, cy, motion_ratio))

        self._prev_gray = gray

        # Prune old motion samples outside the sliding window
        cutoff = ts - self.history_seconds
        while self._motion_history and self._motion_history[0][0] < cutoff:
            self._motion_history.popleft()

        # 1. Check dynamic motion gestures first
        motion_gesture = self._classify_motion_history()
        if motion_gesture is not None:
            self._motion_history.clear()
            self._pose_history.clear()
            return motion_gesture

        # 2. If scene is relatively steady, check static hand pose (require 2 consistent frames)
        if motion_ratio <= STATIC_MOTION_CEILING:
            pose = classify_static_hand_pose(rgb)
            self._pose_history.append(pose)
            if pose is not None and len(self._pose_history) >= 2:
                if self._pose_history[-1] == pose and self._pose_history[-2] == pose:
                    self._pose_history.clear()
                    return pose
        else:
            self._pose_history.clear()

        return None

    def _classify_motion_history(self) -> Optional[str]:
        """Analyze recent motion centroids for wave or directional swipe gestures."""
        if len(self._motion_history) < 3:
            return None

        xs = [pt[1] for pt in self._motion_history]
        ys = [pt[2] for pt in self._motion_history]

        # Count horizontal direction reversals with meaningful step size (wave)
        directions: List[int] = []
        last_x = xs[0]
        for x in xs[1:]:
            dx = x - last_x
            if abs(dx) >= WAVE_MIN_STEP_DELTA:
                d = 1 if dx > 0 else -1
                if not directions or directions[-1] != d:
                    directions.append(d)
                last_x = x

        reversals = max(0, len(directions) - 1)
        x_span = max(xs) - min(xs)
        if reversals >= WAVE_MIN_REVERSALS and x_span >= WAVE_MIN_SPAN:
            return "wave"

        # Check crisp directional swipes when there isn't a wave oscillation
        net_dx = xs[-1] - xs[0]
        net_dy = ys[-1] - ys[0]

        if abs(net_dx) >= SWIPE_MIN_DISPLACEMENT and abs(net_dx) > abs(net_dy) * 1.4:
            # Verify mostly monotonic movement
            if net_dx > 0:
                return "swipe_right"
            return "swipe_left"

        if abs(net_dy) >= SWIPE_MIN_DISPLACEMENT and abs(net_dy) > abs(net_dx) * 1.4:
            if net_dy < 0:
                return "swipe_up"
            return "swipe_down"

        return None


def perform_gesture_reaction(
    cli: Any,
    gesture: str,
    with_sound: bool = True,
    with_motion: bool = True,
) -> str:
    """
    Execute Cozmo's reaction to a recognized hand gesture.
    Uses safety.cliff_guard.safe_drive_wheels for any wheel motion so Cozmo never
    drives off an edge while reacting.
    """
    g = gesture.strip().lower()
    is_picked_up = bool(getattr(cli, "robot_picked_up", False))

    if g == "wave":
        _show_gesture_face(cli, "happiness", duration=1.8)
        if with_sound:
            _speak_gesture_phrase(cli, "Hi there!", pitch=1.25)
        if with_motion:
            try:
                cli.set_head_angle(0.45)
                cli.set_lift_height(82.0)
                time.sleep(0.18)
                cli.set_lift_height(50.0)
                time.sleep(0.18)
                cli.set_lift_height(82.0)
                time.sleep(0.18)
                cli.set_lift_height(35.0)
                cli.set_head_angle(0.0)
            except Exception:
                pass
        return "Reacted to 'wave' (waved hello)"

    if g == "swipe_left":
        _show_gesture_face(cli, "curiosity" if hasattr(emotes, "EXPRESSION_MAP") and "curiosity" in emotes.EXPRESSION_MAP else "surprise", duration=1.4)
        if with_sound:
            _speak_gesture_phrase(cli, "Left!", pitch=1.2)
        if with_motion and not is_picked_up:
            try:
                safety.cliff_guard.safe_drive_wheels(cli, left_speed=-80.0, right_speed=80.0, duration=0.35)
            except Exception:
                pass
        return "Reacted to 'swipe_left' (turned left)"

    if g == "swipe_right":
        _show_gesture_face(cli, "surprise", duration=1.4)
        if with_sound:
            _speak_gesture_phrase(cli, "Right!", pitch=1.2)
        if with_motion and not is_picked_up:
            try:
                safety.cliff_guard.safe_drive_wheels(cli, left_speed=80.0, right_speed=-80.0, duration=0.35)
            except Exception:
                pass
        return "Reacted to 'swipe_right' (turned right)"

    if g == "swipe_up":
        _show_gesture_face(cli, "excitement", duration=1.5)
        if with_sound:
            _speak_gesture_phrase(cli, "Up!", pitch=1.3)
        if with_motion:
            try:
                cli.set_head_angle(0.6)
                cli.set_lift_height(88.0)
                time.sleep(0.4)
                cli.set_lift_height(35.0)
                cli.set_head_angle(0.0)
            except Exception:
                pass
        return "Reacted to 'swipe_up' (raised head & lift)"

    if g == "swipe_down":
        _show_gesture_face(cli, "sleepy", duration=1.5)
        if with_sound:
            _speak_gesture_phrase(cli, "Down!", pitch=0.95)
        if with_motion:
            try:
                cli.set_head_angle(-0.35)
                cli.set_lift_height(32.0)
                time.sleep(0.4)
                cli.set_head_angle(0.0)
            except Exception:
                pass
        return "Reacted to 'swipe_down' (lowered head & lift)"

    if g == "open_palm":
        try:
            cli.stop_all_motors()
        except Exception:
            pass
        _show_gesture_face(cli, "amazement", duration=1.6)
        if with_sound:
            _speak_gesture_phrase(cli, "High five!", pitch=1.25)
        if with_motion:
            try:
                cli.set_head_angle(0.4)
                cli.set_lift_height(78.0)
                time.sleep(0.35)
                cli.set_lift_height(35.0)
                cli.set_head_angle(0.0)
            except Exception:
                pass
        return "Reacted to 'open_palm' (stopped motors & high-fived)"

    if g == "fist":
        _show_gesture_face(cli, "excitement", duration=1.5)
        if with_sound:
            _speak_gesture_phrase(cli, "Fist bump!", pitch=1.15)
        if with_motion and not is_picked_up:
            try:
                safety.cliff_guard.safe_drive_wheels(cli, left_speed=75.0, right_speed=75.0, duration=0.22)
                safety.cliff_guard.safe_drive_wheels(cli, left_speed=-75.0, right_speed=-75.0, duration=0.22)
            except Exception:
                pass
        return "Reacted to 'fist' (playful fist bump)"

    return f"Unknown gesture '{gesture}'"


class GestureController:
    """
    Background camera-stream watcher that detects hand gestures and triggers Cozmo reactions.
    Non-blocking on PyCozmo's receiver thread.
    """

    def __init__(
        self,
        enabled: Optional[bool] = None,
        with_sound: bool = True,
        with_motion: bool = True,
        cooldown_sec: float = 2.5,
        min_frame_interval: float = 0.08,
    ):
        self.enabled: bool = (
            _default_gesture_enabled_from_env() if enabled is None else bool(enabled)
        )
        self.with_sound: bool = bool(with_sound)
        self.with_motion: bool = bool(with_motion)
        self.cooldown_sec: float = max(0.2, float(cooldown_sec))
        self.min_frame_interval: float = max(0.01, float(min_frame_interval))

        self._lock = threading.Lock()
        self._cli: Optional[Any] = None
        self._handler: Any = None
        self._detector = GestureDetector()

        self._latest_frame: Optional[Tuple[float, PIL.Image.Image]] = None
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self._last_gesture: Optional[str] = None
        self._last_gesture_time: Optional[float] = None
        self._last_reaction_monotonic: float = 0.0
        self._gesture_count: int = 0

    @property
    def is_attached(self) -> bool:
        with self._lock:
            return self._cli is not None and self._handler is not None

    def attach(self, cli: Any) -> None:
        """Bind to a connected PyCozmo client and start watching if enabled."""
        with self._lock:
            if self._cli is not None and self._cli is not cli:
                self._detach_locked()
            self._cli = cli
            if self.enabled and self._handler is None:
                self._start_locked(cli)

    def detach(self) -> None:
        """Stop watching and clear client reference."""
        with self._lock:
            self._detach_locked()
            self._cli = None

    def _start_locked(self, cli: Any) -> None:
        self._detector.reset()
        self._latest_frame = None
        self._stop_event.clear()
        self._frame_event.clear()
        self._handler = cli.add_handler(
            self._get_camera_event_type(),
            self._on_camera_image,
        )
        self._worker = threading.Thread(
            target=self._worker_loop,
            args=(cli, self._stop_event),
            daemon=True,
            name="CozmoGestureWatcher",
        )
        self._worker.start()

    def _detach_locked(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        if self._cli is not None and self._handler is not None:
            try:
                self._cli.del_handler(self._get_camera_event_type(), self._handler)
            except Exception:
                pass
            self._handler = None
        self._latest_frame = None

    @staticmethod
    def _get_camera_event_type() -> Any:
        import pycozmo
        return pycozmo.event.EvtNewRawCameraImage

    def configure(
        self,
        enabled: Optional[bool] = None,
        with_sound: Optional[bool] = None,
        with_motion: Optional[bool] = None,
        cooldown_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Enable/disable background gesture watching and update reaction settings."""
        with self._lock:
            if with_sound is not None:
                self.with_sound = bool(with_sound)
            if with_motion is not None:
                self.with_motion = bool(with_motion)
            if cooldown_sec is not None:
                self.cooldown_sec = max(0.2, float(cooldown_sec))
            if enabled is not None:
                self.enabled = bool(enabled)

            cli = self._cli
            should_run = self.enabled and cli is not None
            is_running = self._handler is not None

            if should_run and not is_running and cli is not None:
                self._start_locked(cli)
            elif not should_run and is_running:
                self._detach_locked()

        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "attached": self._cli is not None and self._handler is not None,
                "with_sound": self.with_sound,
                "with_motion": self.with_motion,
                "cooldown_sec": self.cooldown_sec,
                "last_gesture": self._last_gesture,
                "last_gesture_time": self._last_gesture_time,
                "gesture_count": self._gesture_count,
                "supported_gestures": list(SUPPORTED_GESTURES),
            }

    def _on_camera_image(self, cli: Any, image: PIL.Image.Image) -> None:
        """PyCozmo camera callback — copies frame reference and wakes worker thread."""
        del cli
        now = time.monotonic()
        with self._lock:
            if not self.enabled:
                return
            self._latest_frame = (now, image)
        self._frame_event.set()

    def _worker_loop(self, cli: Any, stop_event: threading.Event) -> None:
        last_processed = 0.0
        while not stop_event.is_set():
            self._frame_event.wait(timeout=0.5)
            self._frame_event.clear()
            if stop_event.is_set():
                break

            with self._lock:
                item = self._latest_frame
                self._latest_frame = None
                cooldown = self.cooldown_sec
                min_interval = self.min_frame_interval
                with_sound = self.with_sound
                with_motion = self.with_motion

            if item is None:
                continue

            ts, image = item
            if ts - last_processed < min_interval:
                continue
            last_processed = ts

            gesture = self._detector.process_frame(image, timestamp=ts)
            if gesture is None:
                continue

            now_mono = time.monotonic()
            if now_mono - self._last_reaction_monotonic < cooldown:
                continue

            self._last_reaction_monotonic = now_mono
            with self._lock:
                self._last_gesture = gesture
                self._last_gesture_time = time.time()
                self._gesture_count += 1

            perform_gesture_reaction(
                cli,
                gesture=gesture,
                with_sound=with_sound,
                with_motion=with_motion,
            )


def detect_gesture_once(
    cli: Any,
    timeout: float = 2.0,
    max_frames: int = 12,
    react: bool = True,
    with_sound: bool = True,
    with_motion: bool = True,
) -> Dict[str, Any]:
    """
    Capture a short burst of frames from Cozmo's camera and detect any hand gesture.
    Optionally triggers Cozmo's reaction immediately when detected.
    """
    import pycozmo

    detector = GestureDetector()
    done_event = threading.Event()
    result_holder: Dict[str, Any] = {"gesture": None, "frames_analyzed": 0}
    lock = threading.Lock()

    def _on_frame(c: Any, image: PIL.Image.Image) -> None:
        del c
        with lock:
            if done_event.is_set():
                return
            result_holder["frames_analyzed"] += 1
            gesture = detector.process_frame(image, timestamp=time.monotonic())
            if gesture is not None:
                result_holder["gesture"] = gesture
                done_event.set()
            elif result_holder["frames_analyzed"] >= max_frames:
                done_event.set()

    handler = cli.add_handler(pycozmo.event.EvtNewRawCameraImage, _on_frame)
    try:
        done_event.wait(timeout=max(0.2, float(timeout)))
    finally:
        try:
            cli.del_handler(pycozmo.event.EvtNewRawCameraImage, handler)
        except Exception:
            pass

    gesture = result_holder["gesture"]
    reaction_msg = None
    if gesture and react:
        reaction_msg = perform_gesture_reaction(
            cli,
            gesture=gesture,
            with_sound=with_sound,
            with_motion=with_motion,
        )

    return {
        "gesture": gesture,
        "frames_analyzed": result_holder["frames_analyzed"],
        "reaction": reaction_msg,
    }


# Global singleton gesture controller used by server.py
gesture_controller = GestureController()


def attach_gesture_watcher(cli: Any) -> None:
    """Attach the global gesture controller to a connected PyCozmo client."""
    gesture_controller.attach(cli)


def detach_gesture_watcher() -> None:
    """Detach the global gesture controller."""
    gesture_controller.detach()
