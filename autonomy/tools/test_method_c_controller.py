"""Controller pulse protocol tests using a fake serial device."""
import time
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from method_c_controller import (ControllerSender, FrameFileSource,
                                 center_offset_commands, crop_letterbox)


class Clock:
    now = 10.0

    def __call__(self):
        return self.now


class FakeSerial:
    def __init__(self, banner=b"Ready v4.\n"):
        self.banner = banner
        self.writes = []
        self.closed = False

    def read(self, size):
        banner, self.banner = self.banner, b""
        return banner

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class SenderTests(unittest.TestCase):
    def test_frame_file_requires_fresh_capture_and_run_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            source = FrameFileSource(path, max_age_s=1)
            self.assertFalse(source.foreground())
            Image.fromarray(np.full((126, 224, 3), 80, dtype=np.uint8)).save(path)
            control = path.with_suffix(".control")
            control.write_text("pause", encoding="ascii")
            self.assertFalse(source.foreground())
            control.write_text("run", encoding="ascii")
            self.assertTrue(source.foreground())
            self.assertEqual(source.read().shape, (126, 224, 3))
            old = time.time() - 3
            os.utime(path, (old, old))
            self.assertFalse(source.foreground())
            control.write_text("stop", encoding="ascii")
            self.assertTrue(source.stop_requested())

    def test_center_offset_commands_set_each_channel_and_save(self):
        offsets = (7, -13, 52, -1)
        commands = center_offset_commands(offsets)
        values = [0, 0, 0, 0]
        step = 50
        mapping = {ord("w"): (0, 1), ord("s"): (0, -1),
                   ord("d"): (1, 1), ord("a"): (1, -1),
                   ord("i"): (2, 1), ord("k"): (2, -1),
                   ord("l"): (3, 1), ord("j"): (3, -1)}
        for command in commands[:-2]:
            if command == ord("-"):
                step //= 2
            elif command == ord("+"):
                step *= 2
            else:
                channel, sign = mapping[command]
                values[channel] += sign * step
        self.assertEqual(tuple(values), offsets)
        self.assertEqual(commands[-2:], b"xc")
        self.assertEqual(step, 32)  # pulse step restored, not left at 1 us
        self.assertEqual(center_offset_commands((0, 0, 0, 0)), b"")

    def test_short_pulses_release_even_for_repeated_forward(self):
        clock, serial = Clock(), FakeSerial()
        sender = ControllerSender("COM3", serial_factory=lambda *args, **kw: serial,
                                  clock=clock, reset_s=0)
        try:
            sender.resume()
            sender.submit("STRAIGHT")
            sender.wake.set()
            time.sleep(0.03)
            self.assertEqual(serial.writes[-2:], [b"c", b"iii"])
            clock.now += 0.11
            sender.wake.set()
            time.sleep(0.03)
            self.assertEqual(serial.writes[-1], b"c")
            sender.submit("STRAIGHT")
            clock.now += 0.31
            sender.wake.set()
            time.sleep(0.03)
            self.assertEqual(serial.writes[-2:], [b"c", b"iii"])
            sender.pause()
            self.assertEqual(serial.writes[-1], b"c")
            pulses = sender.pulses
            sender.submit("RIGHT")
            time.sleep(0.03)
            self.assertEqual(sender.pulses, pulses)
        finally:
            sender.close()
        self.assertTrue(serial.closed)

    def test_calibrated_pulse_keeps_requested_size(self):
        clock, serial = Clock(), FakeSerial()
        sender = ControllerSender("COM3", serial_factory=lambda *args, **kw: serial,
                                  clock=clock, reset_s=0, center_offsets=(0, 90, 50, 0))
        try:
            sender.resume()
            sender.submit("STRAIGHT")
            sender.wake.set()
            time.sleep(0.03)
            self.assertEqual(serial.writes[-2:], [b"c", b"iiiii"])  # 5 x 32 = 160 us
        finally:
            sender.close()

    def test_letterbox_crop_keeps_video_and_discards_black_bars(self):
        frame = np.zeros((500, 800, 3), dtype=np.uint8)
        frame[120:370] = (80, 120, 160)
        content = crop_letterbox(frame)
        self.assertEqual(content.shape, (250, 800, 3))
        self.assertEqual(tuple(content[0, 0]), (80, 120, 160))

    def test_rejects_unexpected_firmware(self):
        serial = FakeSerial(b"Ready autonomy v1.\n")
        with self.assertRaisesRegex(RuntimeError, "not running stick_pwm_test v4"):
            ControllerSender("COM3", serial_factory=lambda *args, **kw: serial,
                             reset_s=0)
        self.assertTrue(serial.closed)


if __name__ == "__main__":
    unittest.main()
