"""Takeoff timing, arbitration and release tests; never inject real input."""
import unittest

from method_a_virtual_flight import watch_controls
from test_method_a_virtual_flight import Backend, Clock
from virtual_flight_takeoff import TakeoffConfig, TakeoffController


class InputBackend(Backend):
    def __init__(self):
        super().__init__()
        self.held = set()
        self.physical = set()
        self.fail_key = None
        self.fail_up = None

    def down(self, vk):
        return vk in self.held or vk in self.physical

    def send(self, key, mode, up=False):
        self.events.append((key.name,mode,up))
        if up and key.name == self.fail_up:
            raise RuntimeError('key-up failed')
        if up: self.held.discard(key.vk)
        else: self.held.add(key.vk)
        if not up and key.name == self.fail_key:
            raise RuntimeError('ambiguous key-down')


class TakeoffTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.backend = Clock(), InputBackend()
        self.control = TakeoffController(self.backend,object(),clock=self.clock,burst_s=30)

    def arm(self):
        self.control.mark_ready(self.clock(),True)
        self.assertTrue(self.control.arm())
        return self.control.snapshot()['epoch']

    def next_phase(self):
        self.clock.now = self.control.phase_until+.001
        self.control.mark_ready(self.clock(),True)
        self.control.tick()

    def test_exact_sequence_then_fresh_model_handoff(self):
        old_epoch = self.arm()
        self.assertEqual(self.control.phase,'countdown')
        self.assertEqual(self.backend.events,[])
        for expected in ('csc','neutral','climb','settle','model'):
            self.next_phase()
            self.assertEqual(self.control.phase,expected)
        downs = [name for name,_,up in self.backend.events if not up]
        ups = [name for name,_,up in self.backend.events if up]
        self.assertEqual(downs,['S','D','End','Delete','W'])
        self.assertCountEqual(downs,ups)
        self.assertIsNone(self.control.submit('STRAIGHT',self.clock(),old_epoch))
        self.assertEqual(self.control.submit('STRAIGHT',self.clock(),self.control.epoch),'Home')
        self.control.stop()
        self.assertFalse(self.backend.held)
        self.assertTrue(self.control.snapshot()['takeoff_sequence_completed'])
        self.assertFalse(self.control.snapshot()['airborne_verified'])

    def test_policy_is_suppressed_through_all_takeoff_stages(self):
        epoch = self.arm()
        for _ in range(5):
            self.assertIsNone(self.control.submit('RIGHT',self.clock(),epoch))
            self.next_phase()
        self.assertNotIn(('Page Down','scan',False),self.backend.events)

    def test_repeated_f9_does_not_cancel_or_restart_mission_countdown(self):
        self.control.start_only = True
        self.control.mark_ready(self.clock(),True)
        self.assertTrue(self.control.request_start())
        deadline, epoch = self.control.phase_until, self.control.epoch
        self.clock.now += .156
        self.assertFalse(self.control.request_start())
        self.assertTrue(self.control.armed)
        self.assertEqual(self.control.phase,'countdown')
        self.assertEqual(self.control.phase_until,deadline)
        self.assertEqual(self.control.epoch,epoch)
        self.assertEqual(self.backend.events,[])
        self.next_phase()
        self.assertEqual(self.control.phase,'csc')
        self.control.stop('F10')
        self.assertFalse(self.backend.held)

    def test_rejected_f9_is_logged_with_readiness(self):
        self.assertFalse(self.control.request_start())
        events=[]
        while not self.control.events.empty(): events.append(self.control.events.get_nowait())
        self.assertEqual(events[-1]['kind'],'arm_rejected')
        self.assertFalse(events[-1]['fresh_history_ready'])

    def test_stop_releases_entire_csc_and_cannot_restart(self):
        self.arm(); self.next_phase()
        self.assertEqual(len(self.backend.held),4)
        self.control.stop('F10')
        self.assertFalse(self.backend.held)
        self.assertEqual(self.control.phase,'aborted')
        self.assertFalse(self.control.arm())

    def test_focus_loss_during_climb_releases_w(self):
        self.arm()
        for _ in range(3): self.next_phase()
        self.backend.focus = False; self.control.tick()
        self.assertFalse(self.control.armed)
        self.assertFalse(self.backend.held)
        self.assertEqual(self.backend.events[-1],('W','scan',True))

    def test_model_stall_during_csc_releases_without_new_inference(self):
        self.arm(); self.next_phase()
        self.clock.now += .26; self.control.tick()
        self.assertEqual(self.control.phase,'aborted')
        self.assertFalse(self.backend.held)

    def test_phase_overrun_aborts_instead_of_skipping_to_climb(self):
        self.arm(); self.next_phase()
        self.clock.now = self.control.phase_until+.151
        self.control.mark_ready(self.clock(),True); self.control.tick()
        self.assertEqual(self.control.phase,'aborted')
        self.assertFalse(self.backend.held)
        self.assertNotIn(('W','scan',False),self.backend.events)

    def test_partial_chord_failure_releases_all_attempted_keys(self):
        self.arm(); self.backend.fail_key = 'D'
        with self.assertRaises(RuntimeError): self.next_phase()
        self.assertFalse(self.backend.held)
        self.assertEqual(self.backend.events,[('S','scan',False),('D','scan',False),
                                             ('D','scan',True),('S','scan',True)])
        self.assertFalse(self.control.armed)

    def test_one_release_failure_still_releases_other_chord_keys(self):
        self.arm(); self.next_phase(); self.backend.fail_up = 'D'
        with self.assertRaises(RuntimeError): self.control.stop('stop')
        self.assertEqual(self.control.takeoff_held,{'D'})
        self.assertFalse(self.control.armed)
        self.backend.fail_up = None; self.control.stop('retry cleanup')
        self.assertFalse(self.backend.held)

    def test_own_wasd_not_manual_but_other_left_stick_key_is(self):
        self.arm(); self.next_phase()
        self.assertFalse(self.control.manual_stop_keys({0x53,0x44}))
        self.assertEqual(self.control.manual_stop_keys({0x53,0x44,0x41}),{0x41})
        self.next_phase()
        self.assertFalse(self.control.manual_stop_keys({0x53,0x44}))  # sampled before key-up
        self.clock.now += .051
        self.assertEqual(self.control.manual_stop_keys({0x53}),{0x53})

    def test_disabled_mode_never_sends_even_with_fresh_frames(self):
        self.control.enabled = False; self.control.mark_ready(self.clock(),True)
        self.assertFalse(self.control.arm())
        self.control.tick()
        self.assertEqual(self.backend.events,[])

    def test_user_held_stick_prevents_arming(self):
        self.backend.physical.add(0x57)
        self.control.mark_ready(self.clock(),True)
        self.assertFalse(self.control.arm())
        self.assertFalse(self.backend.events)

    def test_invalid_climb_duration_rejected(self):
        for seconds in (0,3,float('nan'),float('inf')):
            with self.assertRaises(ValueError): TakeoffConfig(seconds)

    def test_yaw_follows_takeoff_and_blocks_policy_until_new_epoch(self):
        self.control.takeoff = TakeoffConfig(initial_yaw_deg=30)
        epoch = self.arm()
        for expected in ('csc','neutral','climb','settle','initial_yaw','yaw_settle','model'):
            self.assertIsNone(self.control.submit('RIGHT',self.clock(),epoch))
            self.next_phase()
            self.assertEqual(self.control.phase,expected)
            if expected == 'initial_yaw':
                self.assertAlmostEqual(self.control.phase_until-self.clock(),.5)
                self.assertTrue(self.control.snapshot()['takeoff_sequence_completed'])
                self.assertFalse(self.control.snapshot()['initial_yaw_sequence_completed'])
            elif expected == 'yaw_settle':
                self.assertFalse(self.backend.held)
                self.assertAlmostEqual(self.control.phase_until-self.clock(),1.8)
        downs = [name for name,_,up in self.backend.events if not up]
        self.assertEqual(downs,['S','D','End','Delete','W','D'])
        self.assertIsNone(self.control.submit('STRAIGHT',self.clock(),epoch))
        self.assertEqual(self.control.submit('STRAIGHT',self.clock(),self.control.epoch),'Home')
        self.control.stop()
        state = self.control.snapshot()
        self.assertTrue(state['initialization_completed'])
        self.assertTrue(state['initial_yaw_sequence_completed'])
        self.assertFalse(state['heading_verified'])
        self.assertIsNone(state['initial_yaw']['actual_relative_deg'])

    def test_hovering_yaw_uses_correct_direction_without_takeoff_keys(self):
        for angle,key in ((30,'D'),(-30,'A')):
            with self.subTest(angle=angle):
                self.setUp()
                self.control.takeoff = TakeoffConfig(auto_takeoff=False,initial_yaw_deg=angle)
                self.arm(); self.next_phase()
                self.assertEqual(self.control.phase,'initial_yaw')
                self.assertEqual(self.backend.events,[(key,'scan',False)])
                self.assertFalse(self.control.manual_stop_keys(set(self.backend.held)))
                self.next_phase(); self.next_phase()
                state = self.control.snapshot()
                self.assertTrue(state['initialization_completed'])
                self.assertTrue(state['initial_yaw_sequence_completed'])
                self.assertFalse(state['takeoff_sequence_completed'])
                self.assertEqual(self.backend.events,[(key,'scan',False),(key,'scan',True)])

    def test_zero_yaw_skips_rotation_and_does_not_claim_rotated(self):
        self.assertEqual(TakeoffConfig(auto_takeoff=False).phases,())
        self.arm()
        for _ in range(5): self.next_phase()
        self.assertEqual(self.control.phase,'model')
        self.assertFalse(self.control.snapshot()['initial_yaw_sequence_completed'])
        self.assertNotIn('initial_yaw',[p[0] for p in self.control.takeoff.phases])

    def test_all_abort_paths_release_yaw_and_preserve_log_phase(self):
        for trigger in ('F10','focus','stale','overrun'):
            with self.subTest(trigger=trigger):
                self.setUp()
                self.control.takeoff = TakeoffConfig(auto_takeoff=False,initial_yaw_deg=-30)
                self.arm(); self.next_phase()
                if trigger == 'F10': self.control.stop('F10')
                elif trigger == 'focus':
                    self.backend.focus = False; self.control.tick()
                elif trigger == 'stale':
                    self.clock.now += .26; self.control.tick()
                else:
                    self.clock.now = self.control.phase_until+.151
                    self.control.mark_ready(self.clock(),True); self.control.tick()
                self.assertFalse(self.backend.held)
                self.assertFalse(self.control.armed)
                self.assertFalse(self.control.snapshot()['initial_yaw_sequence_completed'])
                events = []
                while not self.control.events.empty(): events.append(self.control.events.get_nowait())
                releases = [e for e in events if e['kind'] == 'key_up']
                self.assertEqual(releases[-1]['action'],'INITIAL_YAW')
                self.assertEqual(releases[-1]['phase'],'initial_yaw')

    def test_yaw_press_failure_releases_ambiguous_press(self):
        self.control.takeoff = TakeoffConfig(auto_takeoff=False,initial_yaw_deg=-30)
        self.arm(); self.backend.fail_key = 'A'
        with self.assertRaises(RuntimeError): self.next_phase()
        self.assertFalse(self.backend.held)
        self.assertFalse(self.control.armed)

    def test_repeated_f9_does_not_extend_yaw(self):
        self.control.takeoff = TakeoffConfig(auto_takeoff=False,initial_yaw_deg=30)
        self.control.start_only = True
        self.arm(); self.next_phase()
        deadline = self.control.phase_until
        self.clock.now += .1
        self.assertFalse(self.control.request_start())
        self.assertEqual(self.control.phase_until,deadline)
        self.assertEqual(self.backend.events,[('D','scan',False)])
        self.control.stop()

    def test_invalid_yaw_and_timing_bounds_rejected(self):
        for angle,rate in ((91,60),(-91,60),(float('nan'),60),(30,0),(30,float('inf')),
                           (30,14),(30,361),(90,15),(.1,60)):
            with self.subTest(angle=angle,rate=rate), self.assertRaises(ValueError):
                TakeoffConfig(initial_yaw_deg=angle,yaw_rate_dps=rate)
        self.assertEqual(TakeoffConfig(initial_yaw_deg=90,yaw_rate_dps=45).yaw_hold_s,2)

    def test_watchdog_ignores_injected_wasd_but_f10_stops_climb(self):
        clock, backend, control = self.clock, self.backend, self.control
        class StopEvent:
            stopped = False
            def is_set(self): return self.stopped
            def set(self): self.stopped = True
            def wait(self, seconds):
                clock.now += seconds
                control.mark_ready(clock(),True)
                backend.physical.discard(0x78)
                if control.phase == 'climb': backend.physical.add(0x79)
                if clock.now > 17: self.stopped = True
                return self.stopped
        control.mark_ready(clock(),True)
        backend.physical.add(0x78)  # user F9
        stop = StopEvent()
        states = []
        def on_control(state):
            states.append(state['takeoff_phase'])
            if control.used and not state['armed']: stop.set()
        watch_controls(control,stop,control_callback=on_control)
        self.assertIn('climb',states)
        self.assertIn('aborted',states)
        self.assertEqual(control.phase,'aborted')
        self.assertFalse(backend.held)
        self.assertEqual(backend.events[-1],('W','scan',True))


if __name__ == '__main__': unittest.main()
