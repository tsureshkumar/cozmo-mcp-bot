"""Unit tests for wifi.py and cat_pet.py autonomous cat pet."""

import subprocess
import tempfile
import unittest
from unittest import mock

from cozmo_mcp.brain import cat_pet
from cozmo_mcp.brain.memory import CreatureMemory
from cozmo_mcp.robot import wifi


class TestCozmoWifi(unittest.TestCase):
    def test_is_cozmo_ssid(self):
        self.assertTrue(wifi.is_cozmo_ssid("Cozmo_A1B2C3"))
        self.assertTrue(wifi.is_cozmo_ssid("cozmo_123456"))
        self.assertFalse(wifi.is_cozmo_ssid("HomeWiFi"))
        self.assertFalse(wifi.is_cozmo_ssid(None))

    def test_scan_and_connect_macos_mocked(self):
        scan_out = "                            SSID BSSID             RSSI\n                        HomeNet aa:bb:cc:dd:ee:ff -50\n                   Cozmo_1A2B3C 11:22:33:44:55:66 -40\n"
        with mock.patch("cozmo_mcp.robot.wifi.platform.system", return_value="Darwin"), \
             mock.patch("cozmo_mcp.robot.wifi.os.path.exists", return_value=True), \
             mock.patch("cozmo_mcp.robot.wifi.detect_wifi_interface", return_value="en0"), \
             mock.patch("cozmo_mcp.robot.wifi.get_current_ssid", return_value="HomeNet"), \
             mock.patch(
                 "cozmo_mcp.robot.wifi._run_cmd",
                 side_effect=[
                     subprocess.CompletedProcess(["airport", "-s"], 0, scan_out, ""),
                     subprocess.CompletedProcess(["networksetup"], 0, "", ""),
                 ],
             ):
            res = wifi.connect_to_cozmo_wifi()
        self.assertTrue(res["connected"])
        self.assertEqual(res["ssid"], "Cozmo_1A2B3C")
        self.assertFalse(res["already_connected"])

    def test_wait_and_connect_already_connected(self):
        with mock.patch("cozmo_mcp.robot.wifi.detect_wifi_interface", return_value="en0"), \
             mock.patch("cozmo_mcp.robot.wifi.get_current_ssid", return_value="Cozmo_DEADBE"):
            res = wifi.wait_and_connect_cozmo_wifi(max_wait=1.0)
        self.assertTrue(res["connected"])
        self.assertTrue(res["already_connected"])
        self.assertEqual(res["ssid"], "Cozmo_DEADBE")


class TestCatAutonomyEngine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mem = CreatureMemory(self.tmp.name)
        self.cli = mock.MagicMock()
        self.cli.battery_voltage = 4.05
        self.cli.head_angle = 0.0
        self.cli.lift_position = 35.0

    def tearDown(self):
        self.tmp.cleanup()

    def test_assess_battery_tiers(self):
        self.assertEqual(cat_pet.assess_battery(4.10)["tier"], "high")
        self.assertEqual(cat_pet.assess_battery(3.75)["tier"], "medium")
        self.assertEqual(cat_pet.assess_battery(3.58)["tier"], "low")
        self.assertEqual(cat_pet.assess_battery(3.40)["tier"], "critical")
        self.assertEqual(cat_pet.assess_battery(None)["tier"], "unknown")

    def test_step_uses_hardware_and_learns(self):
        engine = cat_pet.CatAutonomyEngine(
            self.cli, memory=self.mem, session_minutes=30.0, probe_backends=False
        )
        with mock.patch.object(engine, "_read_sensors", return_value={
            "battery_voltage": 4.05,
            "battery_percent": 86,
            "battery_tier": "high",
            "cliff_detected": False,
            "is_picked_up": False,
            "low_battery": False,
        }), \
        mock.patch.object(engine, "_observe_camera", return_value={
            "description": "A person waving near a desk.",
            "motion_score": 0.12,
        }), \
        mock.patch.object(engine, "_speak") as speak_mock, \
        mock.patch.object(engine, "_show_face") as face_mock, \
        mock.patch.object(engine, "_safe_drive") as drive_mock:
            snap = engine.step_once()

        self.assertEqual(snap["tick"], 1)
        self.assertEqual(snap["battery"]["tier"], "high")
        self.assertIn("session", snap)
        self.assertEqual(snap["session"]["session_minutes"], 30.0)
        self.assertTrue(face_mock.called)
        self.assertTrue(speak_mock.called or drive_mock.called or self.cli.set_lift_height.called)

        soul = self.mem.get_soul()
        self.assertIn("cat-like", soul["personality"])
        self.assertTrue(soul["preferences"]["action_scores"])
        self.assertEqual(len(self.mem.get_recent_episodes(limit=10)), 1)

    def test_low_battery_conserves_energy_and_paces_slower(self):
        engine = cat_pet.CatAutonomyEngine(
            self.cli, memory=self.mem, session_minutes=30.0, base_interval=6.0, probe_backends=False
        )
        self.assertGreater(engine.current_interval("low"), engine.current_interval("high"))
        dec = engine._fallback_cat_decision("Quiet desk", 0.0, "low", {"phase": "curious_chill"})
        self.assertIn(dec["action"], ("catnap", "meow", "display_mood", "look_around"))


if __name__ == "__main__":
    unittest.main()
