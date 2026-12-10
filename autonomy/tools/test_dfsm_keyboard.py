"""Backend tests; no real keyboard events are sent."""

import threading
import time
import unittest

from dfsm_keyboard import DFSMKeyboardSender


class FakeKeyboard:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def press(self, key):
        with self.lock:
            self.events.append(("down", key))

    def release(self, key):
        with self.lock:
            self.events.append(("up", key))

    def snapshot(self):
        with self.lock:
            return list(self.events)


def wait_for(predicate):
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("timed out waiting for keyboard event")


class DFSMKeyboardTests(unittest.TestCase):
    def test_left_expires_and_releases(self):
        keys = FakeKeyboard()
        sender = DFSMKeyboardSender(keyboard_api=keys, foreground=lambda: True)
        try:
            sender.set("LEFT", 0.05)
            wait_for(lambda: ("down", "delete") in keys.snapshot())
            wait_for(lambda: ("up", "delete") in keys.snapshot())
            self.assertEqual(keys.snapshot(), [("down", "delete"), ("up", "delete")])
        finally:
            sender.close()

    def test_switch_and_stop(self):
        keys = FakeKeyboard()
        sender = DFSMKeyboardSender(keyboard_api=keys, foreground=lambda: True)
        try:
            sender.set("LEFT", 1)
            wait_for(lambda: len(keys.snapshot()) == 1)
            sender.set("RIGHT", 1)
            wait_for(lambda: len(keys.snapshot()) == 3)
            sender.center()
            wait_for(lambda: len(keys.snapshot()) == 4)
            self.assertEqual(keys.snapshot(), [
                ("down", "delete"), ("up", "delete"),
                ("down", "page down"), ("up", "page down"),
            ])
        finally:
            sender.close()

    def test_focus_loss_clears_action(self):
        keys = FakeKeyboard()
        focused = [True]
        sender = DFSMKeyboardSender(keyboard_api=keys, foreground=lambda: focused[0])
        try:
            sender.set("LEFT", 1)
            wait_for(lambda: len(keys.snapshot()) == 1)
            focused[0] = False
            wait_for(lambda: len(keys.snapshot()) == 2)
            focused[0] = True
            time.sleep(0.05)
            self.assertEqual(keys.snapshot(), [("down", "delete"), ("up", "delete")])
        finally:
            sender.close()

    def test_straight_presses_home_then_releases(self):
        keys = FakeKeyboard()
        sender = DFSMKeyboardSender(keyboard_api=keys, foreground=lambda: True)
        try:
            sender.set("STRAIGHT", 0.05)
            wait_for(lambda: len(keys.snapshot()) == 2)
            self.assertEqual(keys.snapshot(), [("down", "home"), ("up", "home")])
        finally:
            sender.close()

    def test_repeated_straight_decisions_return_to_center(self):
        keys = FakeKeyboard()
        sender = DFSMKeyboardSender(keyboard_api=keys, foreground=lambda: True)
        try:
            sender.pulse("STRAIGHT", 0.05, 0.02)
            sender.pulse("STRAIGHT", 0.05, 0.02)
            self.assertEqual(keys.snapshot(), [
                ("down", "home"), ("up", "home"),
                ("down", "home"), ("up", "home"),
            ])
        finally:
            sender.close()

    def test_nonblocking_pulses_keep_a_centered_gap(self):
        keys = FakeKeyboard()
        sender = DFSMKeyboardSender(keyboard_api=keys, foreground=lambda: True)
        try:
            start = time.monotonic()
            self.assertTrue(sender.try_pulse("STRAIGHT", 0.05, 0.05))
            self.assertLess(time.monotonic() - start, 0.04)
            wait_for(lambda: len(keys.snapshot()) == 2)
            self.assertFalse(sender.try_pulse("STRAIGHT", 0.05, 0.05))
            time.sleep(0.08)
            self.assertTrue(sender.try_pulse("STRAIGHT", 0.05, 0.05))
            wait_for(lambda: len(keys.snapshot()) == 4)
            self.assertEqual(keys.snapshot(), [
                ("down", "home"), ("up", "home"),
                ("down", "home"), ("up", "home"),
            ])
        finally:
            sender.close()


if __name__ == "__main__":
    unittest.main()
