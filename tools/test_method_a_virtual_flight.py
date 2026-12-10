"""Simulator output tests using a fake backend; no real keyboard input."""
import unittest

import numpy as np

from method_a_virtual_flight import OutputController, parse_crop, prepare_rgb


class Clock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now


class Backend:
    def __init__(self):
        self.focus = True
        self.modifier = False
        self.events = []
        self.fail_press = False

    def focused(self, target):
        return self.focus

    def modifiers(self):
        return self.modifier

    def send(self, key, mode, up=False):
        self.events.append((key.name,mode,up))
        if self.fail_press and not up:
            raise RuntimeError('SendInput failed')


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.backend = Clock(), Backend()
        self.control = OutputController(self.backend, object(), clock=self.clock)

    def arm(self):
        self.control.mark_ready(self.clock(),True)
        self.assertTrue(self.control.arm())
        return self.control.snapshot()['epoch']

    def test_disabled_observe_can_never_send(self):
        control = OutputController(self.backend,object(),enabled=False,clock=self.clock)
        control.mark_ready(self.clock(),True)
        self.assertFalse(control.arm())
        self.assertIsNone(control.submit('STRAIGHT',self.clock(),0))
        self.assertEqual(self.backend.events,[])

    def test_no_history_cannot_arm(self):
        self.assertFalse(self.control.arm())
        self.assertEqual(self.backend.events,[])

    def test_early_f9_rejection_is_visible_and_does_not_queue_start(self):
        self.assertFalse(self.control.request_start())
        rejected = self.control.snapshot()['last_start_result']
        self.assertFalse(rejected['accepted'])
        self.assertIn('11',rejected['reason'])
        self.control.mark_ready(self.clock(),True)
        self.control.tick()
        self.assertFalse(self.control.armed)
        self.assertEqual(self.backend.events,[])
        self.assertTrue(self.control.request_start())
        accepted = self.control.snapshot()['last_start_result']
        self.assertTrue(accepted['accepted'])
        self.assertGreater(accepted['request_id'],rejected['request_id'])
        self.control.stop()

    def test_start_rejection_distinguishes_focus_modifiers_and_error(self):
        self.control.mark_ready(self.clock(),True)
        self.backend.focus = False
        self.assertFalse(self.control.request_start())
        self.assertIn('前台',self.control.reason)
        self.backend.focus = True; self.backend.modifier = True
        self.assertFalse(self.control.request_start())
        self.assertIn('Shift',self.control.reason)
        self.backend.modifier = False; self.control.error = 'test error'
        self.assertFalse(self.control.request_start())
        self.assertIn('test error',self.control.reason)
        self.assertEqual(self.backend.events,[])

    def test_fresh_action_is_exact_known_key_and_expires(self):
        epoch = self.arm()
        self.assertEqual(self.control.submit('STRAIGHT',self.clock(),epoch),'Home')
        self.clock.now += 0.061
        self.control.tick()
        self.assertEqual(self.backend.events,[('Home','scan',False),('Home','scan',True)])
        self.assertTrue(self.control.snapshot()['armed'])

    def test_switch_releases_old_key_first(self):
        epoch = self.arm()
        self.control.submit('LEFT',self.clock(),epoch)
        self.control.submit('RIGHT',self.clock(),epoch)
        self.control.stop()
        self.assertEqual(self.backend.events,[('Delete','scan',False),('Delete','scan',True),
                                             ('Page Down','scan',False),('Page Down','scan',True)])

    def test_focus_loss_releases_and_does_not_auto_resume(self):
        epoch = self.arm()
        self.control.submit('LEFT',self.clock(),epoch)
        self.backend.focus = False
        self.control.tick()
        self.backend.focus = True
        self.assertFalse(self.control.snapshot()['armed'])
        self.assertIsNone(self.control.submit('RIGHT',self.clock(),epoch))
        self.assertEqual(len(self.backend.events),2)

    def test_old_result_rejected_after_stop_and_rearm(self):
        old_epoch = self.arm()
        self.control.stop()
        self.arm()
        self.assertIsNone(self.control.submit('RIGHT',self.clock(),old_epoch))
        self.assertEqual(self.backend.events,[])

    def test_stale_result_disarms(self):
        epoch = self.arm()
        self.clock.now += 0.16
        self.assertIsNone(self.control.submit('STRAIGHT',10,epoch))
        self.assertFalse(self.control.snapshot()['armed'])

    def test_model_stall_releases_without_next_result(self):
        epoch = self.arm()
        self.control.submit('RIGHT',self.clock(),epoch)
        self.clock.now += 0.3
        self.control.tick()
        self.assertFalse(self.control.snapshot()['armed'])
        self.assertEqual(self.backend.events[-1],('Page Down','scan',True))

    def test_max_burst_expires_even_with_fresh_frames(self):
        self.arm()
        self.clock.now += 10.01
        self.control.mark_ready(self.clock(),True)
        self.control.tick()
        self.assertFalse(self.control.snapshot()['armed'])

    def test_continuous_mode_rearms_after_focus_and_stays_stopped_after_manual_stop(self):
        control = OutputController(self.backend,object(),burst_s=None,
                                   auto_start=True,clock=self.clock)
        control.mark_ready(self.clock(),True)
        first_epoch = control.snapshot()['epoch']
        self.assertTrue(control.snapshot()['armed'])
        self.assertEqual(control.submit('STRAIGHT',self.clock(),first_epoch),'Home')
        self.clock.now += 301
        control.mark_ready(self.clock(),True)
        control.tick()
        self.assertTrue(control.snapshot()['armed'])
        self.assertEqual(self.backend.events[-1],('Home','scan',True))
        self.backend.focus = False
        control.tick()
        self.backend.focus = True
        control.mark_ready(self.clock(),True)
        self.assertTrue(control.snapshot()['armed'])
        self.assertIsNone(control.submit('LEFT',self.clock(),first_epoch))
        control.manual_stop('F10')
        control.mark_ready(self.clock(),True)
        self.assertFalse(control.snapshot()['armed'])
        self.assertTrue(control.request_start())
        self.assertTrue(control.snapshot()['armed'])
        control.stop()

    def test_modifiers_stop_output(self):
        epoch = self.arm()
        self.control.submit('STRAIGHT',self.clock(),epoch)
        self.backend.modifier = True
        self.control.tick()
        self.assertFalse(self.control.snapshot()['armed'])
        self.assertTrue(self.backend.events[-1][2])

    def test_failed_press_attempts_release_and_latches_error(self):
        epoch = self.arm()
        self.backend.fail_press = True
        with self.assertRaises(RuntimeError):
            self.control.submit('LEFT',self.clock(),epoch)
        self.assertEqual(self.backend.events,[('Delete','scan',False),('Delete','scan',True)])
        self.assertFalse(self.control.arm())

    def test_invalid_action_releases_previous_key(self):
        epoch = self.arm()
        self.control.submit('STRAIGHT',self.clock(),epoch)
        with self.assertRaises(ValueError):
            self.control.submit('YAW_LEFT',self.clock(),epoch)
        self.assertFalse(self.control.snapshot()['armed'])
        self.assertTrue(self.backend.events[-1][2])


class ImageTests(unittest.TestCase):
    def test_rgb_channels_and_aspect_ratio(self):
        frame = np.zeros((400,800,3),np.uint8)
        frame[:,:,0] = 200
        frame[:,:,2] = 17
        rgb,roi = prepare_rgb(frame,parse_crop('0.1,0.1,0.9,0.9'))
        self.assertEqual(rgb.shape,(126,224,3))
        self.assertEqual(rgb.dtype,np.uint8)
        self.assertTrue(rgb.flags.writeable)
        self.assertTrue((rgb[:,:,0]==200).all())
        self.assertTrue((rgb[:,:,2]==17).all())
        self.assertAlmostEqual((roi[2]-roi[0])/(roi[3]-roi[1]),224/126,places=2)

    def test_invalid_crop_rejected(self):
        for value in ['0,0,0,1','0,0,2,1','0,1,1,0','nan,0,1,1','0,0,1']:
            with self.assertRaises(ValueError):
                parse_crop(value)


if __name__ == '__main__':
    unittest.main()
