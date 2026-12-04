"""Mission evidence/state tests. All input uses a fake backend, never Windows."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from method_a_virtual_flight_mission import EvidenceWriter, MissionConfig, MissionProgress, MissionSession
from test_method_a_virtual_flight import Backend, Clock


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.progress = MissionProgress(MissionConfig(2,30),self.clock)

    def test_mark_before_start_does_not_count(self):
        self.progress.mark('checkpoint')
        self.assertEqual(self.progress.checkpoints,0)
        self.assertEqual(self.progress.status,'waiting')

    def test_finish_sign_or_elapsed_time_never_automatically_completes(self):
        self.progress.start()
        self.clock.now += 30
        self.assertEqual(self.progress.snapshot()['status'],'running')
        self.assertFalse(self.progress.snapshot()['automated_success_verified'])

    def test_finish_before_all_checkpoints_is_unverified(self):
        self.progress.start(); self.progress.mark('checkpoint'); self.progress.mark('finish')
        self.assertEqual(self.progress.status,'finish_unverified')

    def test_unknown_total_never_becomes_complete(self):
        p = MissionProgress(MissionConfig(),self.clock)
        p.start(); p.mark('checkpoint'); p.mark('finish')
        self.assertEqual(p.status,'finish_unverified')
        self.assertIsNone(p.snapshot()['expected_checkpoints'])

    def test_complete_retains_human_evidence_label(self):
        p = self.progress; p.start(); p.mark('checkpoint')
        self.clock.now += 1.1; p.mark('checkpoint')
        self.assertEqual(p.status,'running')  # reaching last gate isn't FINISH
        p.mark('finish')
        self.assertEqual(p.status,'completed_human_report')
        self.assertFalse(p.snapshot()['automated_success_verified'])
        self.assertFalse(p.snapshot()['order_verified_automatically'])

    def test_checkpoint_debounce_and_upper_bound(self):
        p = self.progress; p.start(); p.mark('checkpoint'); p.mark('checkpoint')
        self.assertEqual(p.checkpoints,1)
        self.clock.now += 1.1; p.mark('checkpoint')
        self.clock.now += 1.1; p.mark('checkpoint')
        self.assertEqual(p.checkpoints,2)

    def test_collision_is_terminal_and_cannot_be_changed_to_success(self):
        p = self.progress; p.start(); p.mark('collision'); p.mark('finish')
        self.assertEqual(p.status,'collision_human_report')
        self.assertIsNone(p.start())

    def test_terminal_duration_is_frozen(self):
        p = self.progress; p.start(); self.clock.now += 8; p.end('interrupted','test')
        self.clock.now += 99
        self.assertEqual(p.snapshot()['elapsed_s'],8)

    def test_invalid_configuration_rejected(self):
        for total, seconds in [(-1,30),(1,0),(1,301),(1,float('nan')),(1.2,30)]:
            with self.assertRaises(ValueError): MissionConfig(total,seconds)
        with self.assertRaises(ValueError):
            MissionConfig(duration_s=10,climb_s=2,initial_yaw_deg=90,yaw_rate_dps=45)


class RecorderTests(unittest.TestCase):
    def test_playable_video_preserves_wall_clock_and_marker_image(self):
        with tempfile.TemporaryDirectory() as folder:
            writer = EvidenceWriter(folder)
            frame = np.full((126,224,3),(120,40,20),np.uint8)
            self.assertTrue(writer.offer(frame,dict(video=True,frame=0,capture_monotonic_s=10.0)))
            self.assertTrue(writer.offer(frame,dict(video=True,frame=8,capture_monotonic_s=10.8),'event_test.jpg'))
            result = writer.close()
            self.assertIsNone(result['error'])
            self.assertEqual(result['video_frames'],5)
            self.assertIn('event_test.jpg',result['evidence_saved'])
            rows = [json.loads(line) for line in (Path(folder)/'video_frames.jsonl').read_text().splitlines()]
            self.assertEqual([r['repeated'] for r in rows],[False,True,True,True,False])
            cap = cv2.VideoCapture(str(Path(folder)/'flight.avi'))
            try:
                ok,image = cap.read()
                self.assertTrue(ok)
                self.assertEqual(image.shape,(580,960,3))
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),5)
            finally: cap.release()

    def test_encoding_error_is_reported_and_thread_exits(self):
        with tempfile.TemporaryDirectory() as folder:
            writer = EvidenceWriter(folder)
            writer.offer(np.zeros((2,2),np.uint8),dict(video=True,frame=0,capture_monotonic_s=1))
            result = writer.close()
            self.assertIsNotNone(result['error'])
            self.assertFalse(writer.worker.is_alive())


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.backend = Backend()
        self.session = MissionSession(self.backend,object(),MissionConfig(1,30,auto_takeoff=False),output=self.tmp.name)
        self.clock = Clock()
        self.session.progress.clock = self.clock
        self.session.runner.controller.clock = self.clock

    def tearDown(self): self.tmp.cleanup()

    def arm(self):
        c = self.session.runner.controller
        c.mark_ready(self.clock(),True); self.assertTrue(c.arm())
        self.session._control(c.snapshot())

    def test_first_arm_starts_timer_and_focus_loss_ends_whole_attempt(self):
        self.arm()
        self.assertEqual(self.session.progress.status,'running')
        self.backend.focus = False
        c = self.session.runner.controller; c.tick(); self.session._control(c.snapshot())
        self.assertEqual(self.session.progress.status,'interrupted')
        self.assertTrue(self.session.runner.stop_event.is_set())
        self.backend.focus = True
        c.mark_ready(self.clock(),True)
        self.assertFalse(c.arm())

    def test_collision_releases_outstanding_key_and_disables_rearm(self):
        self.arm(); c = self.session.runner.controller
        c.submit('STRAIGHT',self.clock(),c.snapshot()['epoch'])
        self.session._hotkey(0x76)
        self.assertEqual(self.backend.events[-1],('Home','scan',True))
        self.assertFalse(c.arm())
        self.assertEqual(self.session.progress.status,'collision_human_report')

    def test_limit_does_not_report_success(self):
        self.arm(); c = self.session.runner.controller
        self.clock.now += 30.01; c.mark_ready(self.clock(),True); c.tick()
        self.session._control(c.snapshot())
        self.assertEqual(self.session.progress.status,'time_limit')

    def test_f8_before_declared_total_still_releases_and_stops(self):
        self.arm(); self.session._hotkey(0x77)
        self.assertEqual(self.session.progress.status,'finish_unverified')
        self.assertTrue(self.session.runner.stop_event.is_set())
        self.assertFalse(self.session.runner.controller.enabled)

    def test_observe_mode_cannot_start_control(self):
        session = MissionSession(self.backend,object(),MissionConfig(),observe=True,output=self.tmp.name)
        session.runner.controller.mark_ready(self.clock(),True)
        self.assertFalse(session.runner.controller.arm())
        self.assertEqual(self.backend.events,[])

    def test_startup_feedback_requires_fresh_history_and_f9_retry(self):
        feedback = []
        self.session.callback = lambda kind,value: feedback.append((kind,value))
        c = self.session.runner.controller
        self.assertFalse(c.request_start())
        self.session._control(c.snapshot())
        self.session._control(c.snapshot())  # watcher may call hundreds of times
        cues = [value for kind,value in feedback if kind == 'startup']
        self.assertEqual([v['kind'] for v in cues],['rejected'])
        c.mark_ready(self.clock(),True)
        row = dict(history_frames=11,output=c.snapshot())
        self.session._callback('decision',row)
        self.session._callback('decision',row)
        cues = [value for kind,value in feedback if kind == 'startup']
        self.assertEqual([v['kind'] for v in cues],['rejected','ready'])
        self.assertFalse(c.armed)
        self.assertEqual(self.backend.events,[])
        self.assertTrue(c.request_start()); self.session._control(c.snapshot())
        cues = [value for kind,value in feedback if kind == 'startup']
        self.assertEqual([v['kind'] for v in cues],['rejected','ready','accepted'])
        self.assertEqual(self.session.progress.status,'running')
        c.stop()

    def test_no_ready_notification_when_observe_or_out_of_focus(self):
        feedback = []
        self.session.callback = lambda kind,value: feedback.append((kind,value))
        c = self.session.runner.controller
        c.mark_ready(self.clock(),True)
        row = dict(history_frames=11,output=c.snapshot())
        self.backend.focus = False
        self.session._callback('decision',row)
        self.backend.focus = True; c.enabled = False
        self.session._callback('decision',row)
        self.assertFalse([v for k,v in feedback if k == 'startup'])
        self.assertEqual(self.backend.events,[])

    def test_hovering_rotation_is_wired_and_collision_releases_yaw(self):
        from test_virtual_flight_takeoff import InputBackend
        backend = InputBackend()
        session = MissionSession(backend,object(),
            MissionConfig(0,30,auto_takeoff=False,initial_yaw_deg=30),output=self.tmp.name)
        session.progress.clock = self.clock
        c = session.runner.controller; c.clock = self.clock
        c.mark_ready(self.clock(),True); self.assertTrue(c.arm()); session._control(c.snapshot())
        self.clock.now = c.phase_until+.001
        c.mark_ready(self.clock(),True); c.tick(); session._control(c.snapshot())
        self.assertEqual(c.phase,'initial_yaw')
        session._hotkey(0x75)  # Don't count checkpoints before model handoff.
        self.assertEqual(session.progress.checkpoints,0)
        self.assertEqual(session.progress.events[-1]['reason'],'initialization_not_finished')
        session._hotkey(0x76)
        self.assertFalse(backend.held)
        self.assertEqual(backend.events,[('D','scan',False),('D','scan',True)])
        self.assertTrue(session.runner.stop_event.is_set())


class OfflineIntegrationTests(unittest.TestCase):
    def test_inference_recording_reporting_pipeline_with_fake_capture(self):
        class Target: exe = 'fake-simulator.exe'
        class FakeBackend(Backend):
            def down(self,vk): return False
            def activate(self,target): pass
            def capture(self,target,screen):
                import time
                stamp = time.perf_counter()
                return np.full((126,224,3),(120,30,60),np.uint8),stamp,dict(left=0,top=0,width=224,height=126)
        class Pipeline:
            def reset(self): pass
            def step(self,rgb,goal,state,t,st):
                return dict(action_name='STRAIGHT',action_id=1,probabilities=[.1,.8,.1],value=0,policy_ms=0,
                            depth_ms=0,processing_ms=0,timestamp_s=t)
        with tempfile.TemporaryDirectory() as folder, patch('method_a_virtual_flight.load_pipeline',return_value=Pipeline()):
            backend = FakeBackend()
            session = MissionSession(backend,Target(),MissionConfig(3,10,auto_takeoff=False,initial_yaw_deg=30),observe=True,max_frames=4,output=folder)
            session.run()
            report = json.loads((Path(folder)/'mission_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'],'not_started')
            self.assertEqual(report['inference']['frames'],4)
            self.assertFalse(report['automated_success_verified'])
            self.assertEqual(report['inference']['key_down_events'],0)
            self.assertIsNone(report['recording']['error'])
            self.assertEqual(backend.events,[])
            self.assertEqual(report['initial_yaw']['requested_relative_deg'],30)
            self.assertEqual(report['initial_yaw']['planned_hold_s'],.5)
            self.assertFalse(report['initial_yaw']['sequence_completed'])
            self.assertFalse(report['initial_yaw']['heading_verified'])
            config = json.loads((Path(folder)/'mission_config.json').read_text(encoding='utf-8'))
            self.assertEqual([p[0] for p in config['takeoff_phases']],['countdown','initial_yaw','yaw_settle'])
            self.assertFalse(config['auto_takeoff'])
            self.assertTrue((Path(folder)/'report.txt').exists())


if __name__ == '__main__': unittest.main()
