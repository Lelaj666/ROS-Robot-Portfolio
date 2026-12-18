"""Validate native K1 demonstrations and prepare explicit opposite-foot augmentation.

Mirroring and time dilation create reference trajectories, not trained skills or
verified ball contacts. Native source arrays are always loaded without pickle.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .robot_spec import K1
from .retarget import resample
from .motion_extension import collision_minimum


def infer_fps(qpos, qvel):
    delta = np.diff(qpos[:,:3], axis=0)
    mid = (qvel[1:,:3] + qvel[:-1,:3]) * .5
    norm = float((mid*mid).sum())
    if norm < 1e-8:
        raise ValueError('Insufficient root motion to infer an omitted frame rate')
    dt = float((delta*mid).sum()/norm)
    if dt <= 0:
        raise ValueError('Invalid position/velocity time alignment')
    estimate = 1/dt
    standards = np.array([25,30,50,60,90,100,120,200,250,500])
    fps = float(standards[np.argmin(abs(standards-estimate))])
    error = float(np.linalg.norm(delta-dt*mid)/max(np.linalg.norm(delta),1e-12))
    if abs(estimate-fps)/fps > .01 or error > .06:
        raise ValueError(f'Unreliable frame-rate inference: {estimate:.3f} Hz, error {error:.4f}')
    return fps, {'fps_source':'root_position_velocity_fit', 'fps_estimate':float(estimate),
                 'fps_fit_relative_error':error}


def canonical_heading(states):
    result = np.array(states, dtype=np.float64, copy=True)
    rotation = Rotation.from_quat(result[:,3:7])
    first = rotation.as_matrix()[0]
    yaw = float(np.arctan2(first[1,0],first[0,0]))
    turn = Rotation.from_euler('z',-yaw)
    result[:,:2] -= result[0,:2].copy()
    result[:,:3] = turn.apply(result[:,:3])
    result[:,3:7] = (turn*rotation).as_quat()
    return result


def load_native_k1(path):
    with np.load(path, allow_pickle=False) as data:
        qpos, qvel = data['qpos'].astype(float), data['qvel'].astype(float)
        positions, quats = data['xpos'].astype(float), data['xquat'].astype(float)
    count = len(qpos)
    if (qpos.shape != (count,29) or qvel.shape != (count,28) or count < 3
            or positions.shape != (count,24,3) or quats.shape != (count,24,4)):
        raise ValueError('Native K1 demonstration schema does not match the expected 22-DOF model')
    if not all(np.isfinite(a).all() for a in (qpos,qvel,positions,quats)):
        raise ValueError('Non-finite native demonstration')
    if np.max(abs(np.linalg.norm(quats,axis=-1)-1)) > 1e-4:
        raise ValueError('Invalid recorded body quaternions')
    # The recorded free-root body establishes WXYZ independently of filenames.
    root_q = qpos[:,3:7]/np.linalg.norm(qpos[:,3:7],axis=-1,keepdims=True)
    body_q = quats[:,1]/np.linalg.norm(quats[:,1],axis=-1,keepdims=True)
    root_error = 2*np.arccos(np.clip(abs(np.sum(root_q*body_q,axis=-1)),0,1))
    # Body arrays lag qpos by about 2 ms in these simulator recordings.
    if root_error.max() > .03:
        raise ValueError('Root quaternion convention does not match recorded body states')
    fps, time_info = infer_fps(qpos,qvel)
    model = mujoco.MjModel.from_xml_path(str(K1.mjcf_path))
    actual = [model.joint(j).name for j in range(1,model.njnt)]
    if actual != list(K1.joint_names):
        raise ValueError('The native model joint order changed')
    matrices = Rotation.from_quat(quats.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(count,24,3,3)
    adjustments = {}
    for body in range(2,model.nbody):
        parent = model.body_parentid[body]
        local = np.einsum('nji,nj->ni',matrices[:,parent],positions[:,body]-positions[:,parent])
        # The first recorded body array is a partially updated simulator state;
        # all later frames have rigid, constant parent/child offsets. qpos itself
        # is retained. Do not let this one diagnostic frame alter calibration.
        offset = np.median(local[1:],axis=0)
        if np.max(np.std(local[1:],axis=0)) > 1e-5:
            raise ValueError(f'Inconsistent source body order/geometry at {model.body(body).name}')
        change = offset-model.body_pos[body]
        if np.linalg.norm(change) > .001:
            if model.body(body).name not in {'Left_Hip_Pitch','Right_Hip_Pitch'} or np.max(abs(change-[0,0,.015])) > 1e-4:
                raise ValueError(f'Unknown source K1 geometry difference at {model.body(body).name}: {change}')
            adjustments[model.body(body).name] = {'source':offset.tolist(), 'target':model.body_pos[body].tolist()}
            # Calibrate a temporary source model only. Target assets stay untouched.
            model.body_pos[body] = offset
    state = mujoco.MjData(model)
    max_position, max_angle = 0., 0.
    for frame in range(1,count):
        state.qpos[:] = qpos[frame]
        mujoco.mj_kinematics(model,state)
        error = ((state.xpos[1:]-state.xpos[1]) - (positions[frame,1:]-positions[frame,1]))
        max_position = max(max_position,float(np.linalg.norm(error,axis=-1).max()))
        dot = abs(np.sum(state.xquat[1:]*quats[frame,1:],axis=-1))
        max_angle = max(max_angle,float((2*np.arccos(np.clip(dot,0,1))).max()))
    # Recorded body state and qpos are offset slightly within a simulator step.
    # A wrong side/order/axis convention exceeds these bounds by a large margin.
    if max_position > .025 or max_angle > .15:
        raise ValueError(f'Native K1 convention validation failed: {max_position:.4f} m / {max_angle:.3f} rad')
    states = np.c_[qpos[:,:3],qpos[:,[4,5,6,3]],qpos[:,7:]]
    return canonical_heading(states), fps, {'source_fps':fps, 'source_frames':count,
        'source_quaternion_order':'wxyz', 'source_joint_names':actual,
        'source_model_body_offsets':adjustments,
        'body_state_validation_start_frame':1,
        'source_root_body_orientation_max_error_rad':float(root_error.max()),
        'source_fk_max_relative_position_error_m':max_position,
        'source_fk_max_rotation_error_rad':max_angle, **time_info}


def prepare_reference(states, fps, safety_fraction=.8):
    model = mujoco.MjModel.from_xml_path(str(K1.mjcf_path))
    source = canonical_heading(states)
    lo, hi = model.jnt_range[1:].T
    original_q = source[:,7:].copy()
    source[:,7:] = np.clip(original_q,lo,hi)
    limits = np.array([m.velocity for m in K1.motors])
    speed_ratio = float(np.max(abs(np.diff(source[:,7:],axis=0))*fps/limits))
    factor = max(1.,speed_ratio/safety_fraction*1.001)
    # Slow the whole reference consistently, rather than independently clipping
    # joint rates and changing which foot/root poses occur together.
    p, quat, q = resample(source[:,:3],source[:,[6,3,4,5]],source[:,7:],fps/factor)
    result = np.c_[p,quat[:,[1,2,3,0]],q].astype(np.float64)
    low, _ = collision_minimum(model,result,K1.joint_names)
    lift = np.maximum(.002-low,0)
    result[:,2] += lift
    final_ratio = float(np.max(abs(np.diff(result[:,7:],axis=0))*50/limits))
    if final_ratio > safety_fraction+1e-4:
        raise ValueError('Time scaling did not respect motor velocity limits')
    return result, {'max_joint_limit_correction_rad':float(np.max(abs(source[:,7:]-original_q))),
        'time_scale_factor':factor, 'source_max_joint_speed_fraction':speed_ratio,
        'max_joint_speed_fraction':final_ratio, 'max_ground_lift_m':float(lift.max()),
        'minimum_collision_height_m':float((low+lift).min()), 'dynamic_validation':'not_performed'}


def mirror_k1(states):
    states = np.asarray(states)
    result = np.array(states,copy=True)
    reflection = np.diag([1.,-1.,1.])
    result[:,:3] = states[:,:3]@reflection
    rotations = Rotation.from_quat(states[:,3:7]).as_matrix()
    result[:,3:7] = Rotation.from_matrix(reflection@rotations@reflection).as_quat()
    names = list(K1.joint_names)
    for target,name in enumerate(names):
        opposite = name.replace('Left','TEMP').replace('Right','Left').replace('TEMP','Right')
        sign = -1 if name.endswith(('Roll','Yaw','yaw')) else 1
        result[:,7+target] = sign*states[:,7+names.index(opposite)]
    return result


def swing_evidence(states):
    """Pose evidence for foot-side labels; does not detect ball contact."""
    model = mujoco.MjModel.from_xml_path(str(K1.mjcf_path))
    data = mujoco.MjData(model)
    ids = [model.body(n).id for n in ('left_foot_link','right_foot_link')]
    feet = []
    for row in states:
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = row[:3],row[[6,3,4,5]],row[7:]
        mujoco.mj_kinematics(model,data)
        feet.append(data.xpos[ids].copy())
    feet = np.array(feet)
    R = Rotation.from_quat(states[:,3:7]).as_matrix()
    local = np.einsum('nji,nkj->nki',R,feet-states[:,None,:3])
    velocity = np.gradient(local,.02,axis=0)
    return {side:{'max_foot_height_m':float(feet[:,i,2].max()),
                  'max_forward_reach_m':float(local[:,i,0].max()),
                  'peak_forward_swing_m_s':float(velocity[:,i,0].max())}
            for i,side in enumerate(('left','right'))}
