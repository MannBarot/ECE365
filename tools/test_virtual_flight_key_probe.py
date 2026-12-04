"""Input and recording tests; never emit real Windows key events."""
import json
from pathlib import Path
import tempfile
import threading
import unittest

from virtual_flight_key_probe import KEYS, Recorder, make_event, pulse


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeInput:
    def __init__(self, clock):
        self.clock = clock
        self.events = []
        self.focus = True
        self.focus_until = 100
        self.cancel_at = 100
        self.modifier = False
        self.key_held = False
        self.fail_down = False
        self.fail_up_count = 0
        self.activation_error = False

    def activate(self, target):
        if self.activation_error:
            raise RuntimeError("wrong process")

    def focused(self, target):
        return self.focus and self.clock() < self.focus_until

    def cancelled(self):
        return self.clock() >= self.cancel_at

    def modifiers(self):
        return self.modifier

    def down(self, vk):
        return self.key_held

    def numlock(self):
        return True

    def send(self, key, mode, up=False):
        self.events.append((key.name, mode, up, self.clock()))
        if not up and self.fail_down:
            raise RuntimeError("key-down rejected")
        if up and self.fail_up_count:
            self.fail_up_count -= 1
            raise RuntimeError("key-up rejected")


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.backend = FakeInput(self.clock)

    def run_pulse(self, duration=0.4):
        return pulse(self.backend, object(), KEYS["Home"], "scan", duration,
                     threading.Event(), lambda message: None, self.clock, self.clock.sleep)

    def test_nav_and_numpad_are_distinct(self):
        navigation = make_event(KEYS["Up"], "scan", False).data.ki
        numpad = make_event(KEYS["Numpad 8"], "scan", False).data.ki
        self.assertEqual(navigation.wScan, numpad.wScan)
        self.assertEqual(navigation.dwFlags, 0x09)
        self.assertEqual(numpad.dwFlags, 0x08)
        self.assertEqual(make_event(KEYS["Page Down"], "scan", True).data.ki.dwFlags, 0x0B)
        virtual = make_event(KEYS["Page Down"], "vk", False).data.ki
        self.assertEqual((virtual.wVk, virtual.dwFlags), (0x22, 1))

    def test_single_pulse_releases_after_hold(self):
        result = self.run_pulse()
        self.assertEqual(result["status"], "completed")
        self.assertEqual([row[2] for row in self.backend.events], [False, True])
        self.assertGreaterEqual(self.backend.events[0][3], 2)
        held = self.backend.events[1][3] - self.backend.events[0][3]
        self.assertTrue(0.4 <= held <= 0.42)
        self.assertTrue(result["key_up_accepted"])

    def test_no_focus_never_types(self):
        self.backend.focus = False
        self.assertEqual(self.run_pulse()["status"], "cancelled")
        self.assertEqual(self.backend.events, [])

    def test_wrong_process_never_types(self):
        self.backend.activation_error = True
        self.assertEqual(self.run_pulse()["status"], "error")
        self.assertEqual(self.backend.events, [])

    def test_focus_loss_releases_early(self):
        self.backend.focus_until = 2.12
        self.assertEqual(self.run_pulse()["status"], "cancelled")
        self.assertEqual([row[2] for row in self.backend.events], [False, True])
        self.assertLess(self.backend.events[-1][3], 2.2)

    def test_f12_cancels_and_releases(self):
        self.backend.cancel_at = 2.05
        self.assertEqual(self.run_pulse()["status"], "cancelled")
        self.assertTrue(self.backend.events[-1][2])

    def test_modifier_or_existing_key_never_types(self):
        self.backend.modifier = True
        self.run_pulse()
        self.assertEqual(self.backend.events, [])
        self.backend.modifier = False
        self.backend.key_held = True
        self.run_pulse()
        self.assertEqual(self.backend.events, [])

    def test_ambiguous_press_failure_still_releases(self):
        self.backend.fail_down = True
        result = self.run_pulse()
        self.assertEqual(result["status"], "error")
        self.assertTrue(result["key_up_accepted"])
        self.assertTrue(self.backend.events[-1][2])

    def test_release_failure_is_retried_and_reported(self):
        self.backend.fail_up_count = 3
        result = self.run_pulse()
        self.assertEqual(result["status"], "error")
        self.assertFalse(result["key_up_accepted"])
        self.assertEqual(len(self.backend.events), 4)

    def test_invalid_duration_never_types(self):
        for value in (0, -1, 2, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.run_pulse(value)
        self.assertEqual(self.backend.events, [])

    def test_record_requires_completed_trial_and_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = Recorder(directory)
            with self.assertRaises(ValueError):
                recorder.save({"status": "cancelled"}, "右摇杆向前", "是", "")
            trial = {"status": "completed", "key_up_accepted": True, "key": "Home",
                     "input_mode": "scan", "controller_mode": "FPV Remote Controller 2 / Mode 2 / N",
                     "physical_controller": "已连接实体遥控器"}
            with self.assertRaises(ValueError):
                recorder.save(trial, "未确认", "未观察", "")
            row = recorder.save(trial, "右摇杆向前", "是", "观察虚拟摇杆")
            self.assertEqual(row["observed"], "right_forward")
            self.assertEqual(row["mode2_n_expected_action"], "前进（俯仰轴）")
            self.assertTrue(row["released_to_center"])
            saved = json.loads((Path(directory) / 'observations.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(saved["key"], "Home")
            self.assertIn("Home", (Path(directory) / 'keymap.txt').read_text(encoding='utf-8-sig'))
            self.assertEqual(len(Recorder(directory).records), 1)

    def test_no_change_is_observation_not_a_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = {"status": "completed", "key_up_accepted": True, "key": "Page Up",
                     "input_mode": "scan", "controller_mode": "FPV Remote Controller 2 / Mode 2 / N",
                     "physical_controller": "已连接实体遥控器"}
            row = Recorder(directory).save(trial, "没有看到变化", "未观察", "")
            self.assertEqual(row["mode2_n_expected_action"], "")
            self.assertIsNone(row["released_to_center"])


if __name__ == "__main__":
    unittest.main()
