"""Navigation targets only: hardware channel protocol is not supplied."""
import math
import numpy as np
def wrap(x):return (float(x)+math.pi)%(2*math.pi)-math.pi
def observation_from_ned(position_ned,velocity_ned,yaw_rad,goal_ne,ground_z_ned):
    p=np.asarray(position_ned,float);v=np.asarray(velocity_ned,float);g=np.asarray(goal_ne,float)
    if p.shape!=(3,) or v.shape!=(3,) or g.shape!=(2,) or not np.isfinite(np.r_[p,v,g,yaw_rad,ground_z_ned]).all():raise ValueError('Invalid NED telemetry')
    yaw=wrap(yaw_rad);delta=g-p[:2];c,s=math.cos(yaw),math.sin(yaw)
    return [float(np.linalg.norm(delta)),wrap(math.atan2(delta[1],delta[0])-yaw)],[c*v[0]+s*v[1],-s*v[0]+c*v[1],v[2],yaw,float(ground_z_ned-p[2])]
def navigation_intent(action_id,goal,state,heading_setpoint_rad,timestamp_s):
    if type(action_id) is not int or action_id not in (0,1,2):raise ValueError('Action must be0,1,2')
    g=np.asarray(goal,float);st=np.asarray(state,float)
    if g.shape!=(2,) or st.shape!=(5,) or not np.isfinite(np.r_[g,st,heading_setpoint_rad,timestamp_s]).all() or g[0]<0:raise ValueError('Invalid intent input')
    angle=g[1]+st[3];f=np.array([math.cos(angle),math.sin(angle)]);right=np.array([-f[1],f[0]])
    v=(-.5*right,.5*f,.5*right)[action_id]
    c,s=math.cos(st[3]),math.sin(st[3]);body=[c*v[0]+s*v[1],-s*v[0]+c*v[1]]
    done=bool(g[0]<=.5);vz=float(np.clip(2*(st[4]-1.5),-1.5,1.5))
    return dict(schema='afn.navigation_intent.v1',timestamp_s=float(timestamp_s),valid_for_s=.5,
        action_id=action_id,action_name=['LEFT','STRAIGHT','RIGHT'][action_id],goal_reached=done,
        velocity_ned_mps=[0.,0.,0.] if done else [*v.tolist(),vz],velocity_body_xy_mps=[0.,0.] if done else body,
        heading_setpoint_rad=wrap(heading_setpoint_rad),altitude_setpoint_m=1.5,hardware_output_enabled=False)
class ControllerAdapter:
    """Implement YOUR protocol, calibration, timeout, manual override and independent watchdog."""
    def send(self,intent):raise NotImplementedError('No hardware protocol/calibration supplied; no signals sent')
    def stop(self):raise NotImplementedError('Implement device-specific stop/manual override behavior')
