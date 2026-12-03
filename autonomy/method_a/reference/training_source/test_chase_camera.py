import math,tempfile,unittest
from types import SimpleNamespace
import numpy as np
import cosysairsim as a
from chase_camera import ChaseCamera,vec,mat,quat

class MountedClient:
    def __init__(self,yaw=0):
        self.vp=a.Pose(a.Vector3r(2,-3,-1.5),a.euler_to_quaternion(.05,-.1,yaw))
        self.mount=mat(a.euler_to_quaternion(0,0,math.pi));self.scale=.18
        self.origin=np.array([.02,0,0]);self.relative=a.Pose()
    def simSetCameraPose(self,name,pose,vehicle_name):self.relative=pose
    def simGetVehiclePose(self,vehicle_name):return self.vp
    def simGetCameraInfo(self,name,vehicle_name):
        rv=mat(self.vp.orientation)
        pos=vec(self.vp.position)+rv@(self.origin+self.scale*self.mount@vec(self.relative.position))
        rot=rv@self.mount@mat(self.relative.orientation)
        return SimpleNamespace(pose=a.Pose(a.Vector3r(*pos),quat(rot)))

class ChaseTests(unittest.TestCase):
    def test_quaternion_roundtrip_180_and_tilt(self):
        for yaw in [0,math.pi,-2.7,.5]:
            m=mat(a.euler_to_quaternion(.1,-.3,yaw));np.testing.assert_allclose(mat(quat(m)),m,atol=1e-12)
    def test_backward_mount_and_body_scale(self):
        for yaw in [0,math.pi,-.308,1.2]:
            c=MountedClient(yaw);cam=ChaseCamera(SimpleNamespace(client=c,vehicle='Drone1'))
            self.assertAlmostEqual(cam.last['behind_m'],4);self.assertAlmostEqual(cam.last['above_m'],2)
            self.assertAlmostEqual(cam.last['look_at_cosine'],1)
    def test_moves_with_drone_and_keeps_world_height(self):
        c=MountedClient();cam=ChaseCamera(SimpleNamespace(client=c,vehicle='Drone1'))
        p0=np.array(cam.last['camera_position']);delta=np.array([3.,-1.,-.5])
        c.vp.position=a.Vector3r(*(vec(c.vp.position)+delta));cam.update()
        np.testing.assert_allclose(np.array(cam.last['camera_position'])-p0,delta,atol=1e-10)
        c.vp.orientation=a.euler_to_quaternion(.2,-.3,2.4);cam.update()
        self.assertAlmostEqual(cam.last['behind_m'],4);self.assertAlmostEqual(cam.last['above_m'],2)
        self.assertAlmostEqual(cam.last['look_at_cosine'],1)
    def test_video_records_measured_geometry(self):
        from video import Video
        with tempfile.TemporaryDirectory() as d:
            v=Video(SimpleNamespace(client=MountedClient(),vehicle='Drone1'),d,'unused');v.close()
            import json
            from pathlib import Path
            r=json.loads((Path(d)/'video.json').read_text())
            self.assertEqual(r['chase_calibration']['distance_m'],4)
            self.assertAlmostEqual(r['camera_pose']['above_m'],2)
if __name__=='__main__':unittest.main()
