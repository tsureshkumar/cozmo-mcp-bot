import math
import struct
import time
import wave
import tempfile
import os
import pycozmo


def generate_test_wav(filename: str, freq_hz: float = 440.0, duration_sec: float = 2.0) -> str:
    """Generates a 22050 Hz, 16-bit mono PCM WAV file (PyCozmo's native audio format)."""
    sample_rate = 22050
    num_samples = int(sample_rate * duration_sec)
    amplitude = 28000  # ~85% of 16-bit max to avoid clipping

    with wave.open(filename, "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)

        frames = bytearray()
        for i in range(num_samples):
            sample = int(amplitude * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", sample))
        wav_file.writeframes(frames)

    return filename


def run_audio_diagnostics(volume: int = 50000, custom_wav: str | None = None) -> None:
    """
    Connects to Cozmo and runs a stepped audio diagnostic:
      1. Sets speaker volume (0 - 65535)
      2. Plays a clean 440 Hz tone (tests amplifier + speaker without TTS)
      3. Plays a higher 880 Hz tone (tests frequency response / distortion)
    """
    temp_files = []

    try:
        with pycozmo.connect() as cli:
            print(f"[1/4] Connected to Cozmo. Setting volume to {volume}/65535...")
            cli.set_volume(volume)
            time.sleep(0.5)

            if custom_wav and os.path.exists(custom_wav):
                print(f"[2/4] Playing custom WAV file: {custom_wav}")
                cli.play_audio(custom_wav)
                cli.wait_for(pycozmo.event.EvtAudioCompleted)
            else:
                # Test 1: 440 Hz (A4 note) - helps spot power sag or "tick...tick" hiccups
                f1 = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
                temp_files.append(f1)
                generate_test_wav(f1, freq_hz=440.0, duration_sec=2.0)

                print("[2/4] Playing 440 Hz continuous tone (2 seconds)...")
                cli.play_audio(f1)
                cli.wait_for(pycozmo.event.EvtAudioCompleted)
                time.sleep(0.5)

                # Test 2: 880 Hz (A5 note) - checks clarity at higher frequency
                f2 = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
                temp_files.append(f2)
                generate_test_wav(f2, freq_hz=880.0, duration_sec=1.5)

                print("[3/4] Playing 880 Hz continuous tone (1.5 seconds)...")
                cli.play_audio(f2)
                cli.wait_for(pycozmo.event.EvtAudioCompleted)

            print("[4/4] Audio diagnostic complete.")

    finally:
        for path in temp_files:
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    # Start at ~75% volume (50000) to test if max volume (65535) triggers battery voltage sag
    run_audio_diagnostics(volume=15000)

