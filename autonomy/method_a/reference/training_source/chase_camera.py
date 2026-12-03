"""Measured attachment transform; yaw-stabilized rear-above camera for diagnostics only."""
import math
import numpy as np
import cosysairsim as a

def vec(v):return np.array([v.x_val,v.y_val,v.z_val],float)
def mat(q):
    x,y,z,w=np.array([q.x_val,q.y_val,q.z_val,q.w_val],float)/np.linalg.norm([q.x_val,q.y_val,q.z_val,q.w_val])
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def quat(m):
    # Eigenvector conversion avoids trace singularities at a 180-degree mount rotation.
    k=np.array([[m[0,0]-m[1,1]-m[2,2],m[0,1]+m[1,0],m[0,2]+m[2,0],m[2,1]-m[1,2]],
        [m[0,1]+m[1,0],m[1,1]-m[0,0]-m[2,2],m[1,2]+m[2,1],m[0,2]-m[2,0]],
        [m[0,2]+m[2,0],m[1,2]+m[2,1],m[2,2]-m[0,0]-m[1,1],m[1,0]-m[0,1]],
        [m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1],np.trace(m)]])/3
    _,v=np.linalg.eigh(k);q=v[:,-1]
    if q[3]<0:q=-q
    return a.Quaternionr(*q)

class ChaseCamera:
    def __init__(self,env,distance=4.,height=2.):
        self.env=env;self.client=env.client;self.vehicle=env.vehicle;self.name='back_center'
        self.distance=distance;self.height=height
        # Measure local translation origin, all three scale/rotation axes, and orientation.
        # Camera name/back mount and body scale must not be treated as identity transforms.
        samples=[]
        for p in (np.zeros(3),*np.eye(3)):
            self.client.simSetCameraPose(self.name,a.Pose(a.Vector3r(*p),a.Quaternionr()),vehicle_name=self.vehicle)
            vp=self.client.simGetVehiclePose(vehicle_name=self.vehicle)
            cp=self.client.simGetCameraInfo(self.name,vehicle_name=self.vehicle).pose
            rv=mat(vp.orientation)
            samples.append((rv.T@(vec(cp.position)-vec(vp.position)),rv.T@mat(cp.orientation)))
        self.origin=samples[0][0];self.mount_rotation=samples[0][1]
        self.basis=np.column_stack([s[0]-self.origin for s in samples[1:]])
        if not np.isfinite(self.basis).all() or np.linalg.cond(self.basis)>100:
            raise RuntimeError('Camera attachment calibration is ill-conditioned')
        self.inverse=np.linalg.inv(self.basis)
        self.calibration=dict(origin_body=self.origin.tolist(),translation_basis_body=self.basis.tolist(),
            rotation_basis_body=self.mount_rotation.tolist(),distance_m=distance,height_m=height,
            convention='NED; behind vehicle yaw, above in world vertical; look toward vehicle; measured mount compensation')
        self.last=self.update()
    def update(self):
        vp=self.client.simGetVehiclePose(vehicle_name=self.vehicle);rv=mat(vp.orientation)
        yaw=math.atan2(rv[1,0],rv[0,0]);forward=np.array([math.cos(yaw),math.sin(yaw),0.])
        offset=-self.distance*forward+np.array([0.,0.,-self.height])
        pos=self.inverse@(rv.T@offset-self.origin)
        desired=mat(a.euler_to_quaternion(0.,-math.atan2(self.height,self.distance),yaw))
        orientation=quat(self.mount_rotation.T@rv.T@desired)
        self.client.simSetCameraPose(self.name,a.Pose(a.Vector3r(*pos),orientation),vehicle_name=self.vehicle)
        cp=self.client.simGetCameraInfo(self.name,vehicle_name=self.vehicle).pose
        vp2=self.client.simGetVehiclePose(vehicle_name=self.vehicle)
        diff=vec(cp.position)-vec(vp2.position);ray=-diff/np.linalg.norm(diff)
        behind=-float(diff@forward);above=-float(diff[2]);alignment=float(mat(cp.orientation)[:,0]@ray)
        error=float(np.linalg.norm(diff-offset))
        self.last=dict(vehicle_position=vec(vp2.position).tolist(),camera_position=vec(cp.position).tolist(),
            camera_orientation=[cp.orientation.x_val,cp.orientation.y_val,cp.orientation.z_val,cp.orientation.w_val],
            desired_world_offset=offset.tolist(),behind_m=behind,above_m=above,look_at_cosine=alignment,offset_error_m=error)
        if behind<self.distance-.35 or above<self.height-.35 or alignment<.98 or error>.35:
            raise RuntimeError('Chase camera is not behind/above/looking at drone: '+str(self.last))
        return self.last
