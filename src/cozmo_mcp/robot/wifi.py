"""
wifi.py — Automatic Cozmo Wi-Fi discovery and connection for macOS and Linux.

Cozmo 1.0 broadcasts a Wi-Fi Access Point with an SSID like ``Cozmo_XXXXXX``.
This module listens/scans for Cozmo Wi-Fi networks and automatically connects
so the autonomous pet can start without manual intervention.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional


COZMO_SSID_RE = re.compile(r"^cozmo[_-]?[a-z0-9]*$", re.IGNORECASE)
_AIRPORT_BIN = "/System/Library/PrivateFrameworks/Apple80211.framework/Versions/Current/Resources/airport"


def is_cozmo_ssid(ssid: Optional[str]) -> bool:
    """Return True if `ssid` looks like an Anki Cozmo Wi-Fi network."""
    if not ssid or not isinstance(ssid, str):
        return False
    cleaned = ssid.strip()
    return bool(cleaned and (cleaned.lower().startswith("cozmo_") or COZMO_SSID_RE.match(cleaned)))


def _run_cmd(args: List[str], timeout: float = 8.0) -> subprocess.CompletedProcess[str]:
    """Run a system command safely, returning CompletedProcess even on non-zero exit."""
    try:
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        return subprocess.CompletedProcess(args=args, returncode=1, stdout="", stderr=str(exc))


def detect_wifi_interface() -> str:
    """Detect the primary Wi-Fi interface name (e.g. ``en0`` on macOS, ``wlan0`` on Linux)."""
    system = platform.system().lower()
    if system == "darwin":
        res = _run_cmd(["networksetup", "-listallhardwareports"], timeout=5.0)
        if res.returncode == 0 and res.stdout:
            lines = res.stdout.splitlines()
            for idx, line in enumerate(lines):
                if "wi-fi" in line.lower() or "airport" in line.lower():
                    for follow in lines[idx + 1 : idx + 4]:
                        m = re.search(r"Device:\s*(\S+)", follow)
                        if m:
                            return m.group(1)
        return "en0"

    if system == "linux":
        res = _run_cmd(["nmcli", "-t", "-f", "DEVICE,TYPE", "device"], timeout=5.0)
        if res.returncode == 0 and res.stdout:
            for line in res.stdout.splitlines():
                parts = line.strip().split(":")
                if len(parts) >= 2 and parts[1] == "wifi":
                    return parts[0]
        return "wlan0"

    return "wlan0"


def get_current_ssid(interface: Optional[str] = None) -> Optional[str]:
    """Return the currently connected Wi-Fi SSID, or None if unavailable."""
    system = platform.system().lower()
    iface = interface or detect_wifi_interface()

    if system == "darwin":
        res = _run_cmd(["networksetup", "-getairportnetwork", iface], timeout=5.0)
        if res.returncode == 0 and res.stdout:
            m = re.search(r"Current Wi-Fi Network:\s*(.+)", res.stdout)
            if m:
                return m.group(1).strip()
        # Fallback for newer macOS versions where networksetup may redact or differ
        res2 = _run_cmd(["ipconfig", "getsummary", iface], timeout=5.0)
        if res2.returncode == 0 and res2.stdout:
            m = re.search(r"^\s*SSID\s*:\s*(.+)$", res2.stdout, re.MULTILINE)
            if m:
                ssid = m.group(1).strip()
                if ssid and ssid != "<redacted>":
                    return ssid
        return None

    if system == "linux":
        res = _run_cmd(["iwgetid", "-r"], timeout=4.0)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
        res2 = _run_cmd(["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"], timeout=5.0)
        if res2.returncode == 0 and res2.stdout:
            for line in res2.stdout.splitlines():
                if line.startswith("yes:"):
                    return line.split(":", 1)[1].strip() or None
        return None

    return None


def scan_cozmo_ssids(interface: Optional[str] = None) -> List[str]:
    """Scan nearby Wi-Fi networks and return matching Cozmo SSIDs."""
    system = platform.system().lower()
    found: List[str] = []

    if system == "darwin":
        if os.path.exists(_AIRPORT_BIN):
            res = _run_cmd([_AIRPORT_BIN, "-s"], timeout=10.0)
            if res.returncode == 0 and res.stdout:
                for line in res.stdout.splitlines()[1:]:
                    # SSID is left-aligned before BSSID (xx:xx:xx:xx:xx:xx)
                    m = re.match(r"^\s*(.+?)\s+[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5}\b", line)
                    if m:
                        ssid = m.group(1).strip()
                        if is_cozmo_ssid(ssid) and ssid not in found:
                            found.append(ssid)

        if not found:
            res = _run_cmd(["system_profiler", "SPAirPortDataType"], timeout=12.0)
            if res.returncode == 0 and res.stdout:
                for line in res.stdout.splitlines():
                    stripped = line.strip()
                    if stripped.endswith(":"):
                        candidate = stripped[:-1].strip()
                        if is_cozmo_ssid(candidate) and candidate not in found:
                            found.append(candidate)

    elif system == "linux":
        iface = interface or detect_wifi_interface()
        res = _run_cmd(["nmcli", "-t", "-f", "SSID", "dev", "wifi", "list", "ifname", iface], timeout=10.0)
        if res.returncode != 0:
            res = _run_cmd(["nmcli", "-t", "-f", "SSID", "dev", "wifi", "list"], timeout=10.0)
        if res.returncode == 0 and res.stdout:
            for line in res.stdout.splitlines():
                ssid = line.strip()
                if is_cozmo_ssid(ssid) and ssid not in found:
                    found.append(ssid)

    return found


def connect_to_cozmo_wifi(
    ssid: Optional[str] = None,
    password: Optional[str] = None,
    interface: Optional[str] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """
    Connect to a Cozmo Wi-Fi network.

    If `ssid` is None, scans for available Cozmo SSIDs and picks the first match.
    """
    iface = interface or detect_wifi_interface()
    current = get_current_ssid(iface)
    if current and (ssid is None and is_cozmo_ssid(current) or (ssid and current == ssid)):
        return {"connected": True, "ssid": current, "interface": iface, "already_connected": True}

    target_ssid = ssid
    if not target_ssid:
        candidates = scan_cozmo_ssids(iface)
        if not candidates:
            return {"connected": False, "ssid": None, "interface": iface, "error": "No Cozmo Wi-Fi network found"}
        target_ssid = candidates[0]

    pw = password if password is not None else os.environ.get("COZMO_WIFI_PASSWORD")
    system = platform.system().lower()

    if system == "darwin":
        cmd = ["networksetup", "-setairportnetwork", iface, target_ssid]
        if pw:
            cmd.append(pw)
        res = _run_cmd(cmd, timeout=timeout)
        ok = res.returncode == 0 and "could not find network" not in (res.stderr + res.stdout).lower()
        return {
            "connected": ok,
            "ssid": target_ssid,
            "interface": iface,
            "already_connected": False,
            "error": None if ok else (res.stderr or res.stdout or "Failed to join network").strip(),
        }

    if system == "linux":
        cmd = ["nmcli", "dev", "wifi", "connect", target_ssid, "ifname", iface]
        if pw:
            cmd.extend(["password", pw])
        res = _run_cmd(cmd, timeout=timeout)
        ok = res.returncode == 0
        return {
            "connected": ok,
            "ssid": target_ssid,
            "interface": iface,
            "already_connected": False,
            "error": None if ok else (res.stderr or res.stdout or "Failed to join network").strip(),
        }

    return {
        "connected": False,
        "ssid": target_ssid,
        "interface": iface,
        "error": f"Unsupported OS for Wi-Fi auto-connect: {platform.system()}",
    }


def wait_and_connect_cozmo_wifi(
    ssid: Optional[str] = None,
    password: Optional[str] = None,
    poll_interval: float = 3.0,
    max_wait: Optional[float] = None,
    stop_event: Optional[threading.Event] = None,
    on_status: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Listen/poll for a Cozmo Wi-Fi network and connect automatically when it appears.

    Returns a status dict with ``connected=True`` once connected, or ``connected=False``
    if stopped or `max_wait` elapsed.
    """
    start = time.time()
    interval = max(1.0, float(poll_interval))
    announced = False

    while True:
        if stop_event and stop_event.is_set():
            return {"connected": False, "ssid": None, "error": "Stopped while waiting for Cozmo Wi-Fi"}

        res = connect_to_cozmo_wifi(ssid=ssid, password=password)
        if res.get("connected"):
            if on_status:
                on_status(f"Connected to Cozmo Wi-Fi: {res.get('ssid')}")
            return res

        if not announced and on_status:
            on_status("Listening for Cozmo Wi-Fi network (power on Cozmo)...")
            announced = True

        if max_wait is not None and (time.time() - start) >= max_wait:
            return res

        if stop_event:
            stop_event.wait(interval)
        else:
            time.sleep(interval)
