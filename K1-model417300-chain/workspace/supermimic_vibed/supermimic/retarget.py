"""Robot-to-K1 pose retargeting with limb-length normalization and bounded batched IK.

The input is already robot motion, not a human skeleton. Missing robot degrees of
freedom are projected onto K1's reachable poses; errors are reported per clip.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp
import torch

from .kinematics import RobotKinematics
from .robot_spec import K1, NUM_J, ROBOT
from .rotations import quat_to_mat, so3_log

PARENTS = (-1, 0, 0, 2, 3, 0, 5, 6, 0, 8, 9, 0, 11, 12)
G1_BODIES = ('pelvis', 'torso_link', 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link',
             'right_hip_roll_link', 'right_knee_link', 'right_ankle_roll_link',
             'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_yaw_link',
             'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_yaw_link')
G1_INDICES = {30: (0, 9, 4, 10, 18, 5, 11, 19, 16, 22, 28, 17, 23, 29),
              39: (0, 11, 6, 12, 25, 7, 13, 26, 23, 29, 35, 24, 30, 36)}
# T1's free root is the chest; its leg/pelvis anchor is below the yaw waist joint.
# K1 has no waist joint, so align the K1 root with that pelvis frame.
T1_BODIES = ('Waist', 'H2', 'Hip_Roll_Left', 'Shank_Left', 'left_foot_link',
             'Hip_Roll_Right', 'Shank_Right', 'right_foot_link',
             'AL2', 'AL3', 'left_hand_link', 'AR2', 'AR3', 'right_hand_link')


def resample(p, quat, q, fps, target_fps=50.0):
    """Interpolate positions/joints and SLERP wxyz quaternions without changing duration."""
    source_time = np.arange(len(p), dtype=np.float64) / fps
    time = np.arange(int(np.floor(source_time[-1] * target_fps + 1e-7)) + 1) / target_fps
    def linear(values):
        flat = values.reshape(len(values), -1)
        out = np.stack([np.interp(time, source_time, flat[:, i]) for i in range(flat.shape[1])], -1)
        return out.reshape((len(time),) + values.shape[1:])
    qs = quat.reshape(len(quat), -1, 4)
    rotations = []
    for body in range(qs.shape[1]):
        xyzw = qs[:, body, [1, 2, 3, 0]]
        rotations.append(Slerp(source_time, Rotation.from_quat(xyzw))(time).as_quat()[:, [3, 0, 1, 2]])
    qr = np.stack(rotations, 1).reshape((len(time),) + quat.shape[1:])
    return linear(p).astype(np.float32), qr.astype(np.float32), linear(q).astype(np.float32)


def breadth_first_joints(model):
    queue, names = deque([0]), []
    while queue:
        b = queue.popleft()
        queue.extend(c for c in range(1, model.nbody) if model.body_parentid[c] == b)
        if model.body_jntnum[b]:
            j = int(model.body_jntadr[b])
            if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                names.append(model.joint(j).name)
    return names


def foot_points(model, foot_name, rest):
    """Collision hull vertices in a foot frame, including fixed descendants."""
    foot = model.body(foot_name).id
    data = mujoco.MjData(model)
    data.qpos[:] = rest
    mujoco.mj_forward(model, data)
    descendants = {foot}
    for body in range(foot + 1, model.nbody):
        if model.body_parentid[body] in descendants:
            descendants.add(body)
    points = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in descendants or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        size = model.geom_size[geom]
        kind = model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[geom])
            begin, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            vertices = model.mesh_vert[begin:begin + count].astype(float)
            if len(vertices) > 12:
                vertices = vertices[ConvexHull(vertices).vertices]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]]) * size
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            # An enclosing cube is conservative for the contact-height projection.
            vertices = np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]]) * size[0]
        else:
            raise ValueError(f'Unsupported foot collision type {kind} in {foot_name}')
        world = vertices @ data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom]
        points.append((world - data.xpos[foot]) @ data.xmat[foot].reshape(3,3))
    if not points:
        raise ValueError(f'No collision geometry for {foot_name}')
    return np.concatenate(points).astype(np.float32)


def sole_height(positions, rotations, points):
    heights = []
    for index, cloud in zip((4,7), points):
        z = rotations[:, index, 2] @ cloud.T + positions[:, index, 2:3]
        heights.append(z.min(-1))
    return np.stack(heights, -1)


class RobotSource:
    def __init__(self, kind, model_path):
        self.kind = kind
        self.model_path = str(model_path)
        self.model = model = mujoco.MjModel.from_xml_path(str(model_path))
        self.names = G1_BODIES if kind == 'g1' else T1_BODIES
        self.body_ids = [model.body(n).id for n in self.names]
        self.joints = breadth_first_joints(model) if kind == 'g1' else [model.joint(j).name for j in range(1, model.njnt)]
        self.joint_qpos = [int(model.jnt_qposadr[model.joint(n).id]) for n in self.joints]
        self.rest = model.qpos0.copy()
        self.rest[:7] = [0,0,0,1,0,0,0]
        self.rest[7:] = 0
        if kind == 't1':
            for name, value in [('Left_Shoulder_Roll', -1.3), ('Right_Shoulder_Roll', 1.3)]:
                self.rest[int(model.jnt_qposadr[model.joint(name).id])] = value
        data = mujoco.MjData(model)
        data.qpos[:] = self.rest
        mujoco.mj_forward(model, data)
        self.rest_p = data.xpos[self.body_ids].astype(np.float32).copy()
        self.rest_p -= self.rest_p[0].copy()
        self.rest_R = data.xmat[self.body_ids].reshape(-1,3,3).astype(np.float32).copy()
        self.feet = [foot_points(model, name, self.rest) for name in (self.names[4], self.names[7])]
        self.rest_height = -float(sole_height(self.rest_p[None], self.rest_R[None], self.feet).min())

    def load(self, path, target_fps=50.0):
        with np.load(path, allow_pickle=False) as d:
            info = {'source_robot': self.kind, 'quaternion_order': 'wxyz'}
            if self.kind == 'g1':
                fps = float(d['fps'].reshape(-1)[0])
                joints = np.asarray(d['joint_pos'], dtype=np.float32)
                body_count = d['body_pos_w'].shape[1]
                if body_count not in G1_INDICES:
                    raise ValueError(f'{path}: unsupported G1 body count {body_count}')
                indices = G1_INDICES[body_count]
                p = d['body_pos_w'][:, indices].astype(np.float32)
                quat = d['body_quat_w'][:, indices].astype(np.float32)
                # Verify the unnamed dataset's body/joint conventions against actual FK.
                data = mujoco.MjData(self.model)
                error = 0.0
                for frame in np.linspace(0, len(joints)-1, 8).astype(int):
                    data.qpos[:3], data.qpos[3:7] = p[frame,0], quat[frame,0]
                    data.qpos[self.joint_qpos] = joints[frame]
                    mujoco.mj_forward(self.model, data)
                    error = max(error, float(np.abs(data.xpos[self.body_ids] - p[frame]).max()))
                if error > 1e-3:
                    raise ValueError(f'{path}: G1 body/joint convention failed FK validation ({error:.4g} m)')
                info['source_fk_max_position_error'] = error
                info['source_joint_order'] = 'isaaclab_breadth_first'
                info['source_body_indices'] = list(indices)
                p, quat, joints = resample(p, quat, joints, fps, target_fps)
            else:
                qpos = np.asarray(d['qpos'], dtype=np.float64)
                if qpos.shape[1] != self.model.nq:
                    raise ValueError(f'{path}: unexpected T1 qpos width {qpos.shape[1]}')
                if 'joint_names' in d.files:
                    given = list(d['joint_names'])
                    if given[1:] != self.joints:
                        raise ValueError(f'{path}: unexpected T1 joint order')
                if 'frequency' in d.files:
                    fps = float(np.asarray(d['frequency']).reshape(-1)[0])
                    info['fps_source'] = 'frequency'
                elif 'fps' in d.files:
                    fps = float(np.asarray(d['fps']).reshape(-1)[0])
                    info['fps_source'] = 'fps'
                else:
                    dp = np.diff(qpos[:,:3], axis=0)
                    velocity = np.asarray(d['qvel'], dtype=float)[:,:3]
                    middle = (velocity[1:] + velocity[:-1]) * 0.5
                    dt = float((dp*middle).sum() / (middle*middle).sum())
                    estimate = 1/dt
                    standards = np.array([25,30,50,60,90,100,120,200,250,500], dtype=float)
                    fps = float(standards[np.argmin(np.abs(standards-estimate))])
                    error = float(np.linalg.norm(dp-dt*middle)/np.linalg.norm(dp))
                    if abs(fps-estimate)/fps > 0.01 or error > 0.05:
                        raise ValueError(f'{path}: missing fps cannot be inferred reliably (estimate={estimate}, error={error})')
                    info.update(fps_source='root_position_velocity_fit', fps_estimate=estimate, fps_fit_relative_error=error)
                root, root_q, joints = resample(qpos[:,:3], qpos[:,3:7], qpos[:,7:], fps, target_fps)
                data = mujoco.MjData(self.model)
                ps, quats = [], []
                for rp, rq, jq in zip(root, root_q, joints):
                    data.qpos[:3], data.qpos[3:7], data.qpos[self.joint_qpos] = rp, rq, jq
                    mujoco.mj_kinematics(self.model, data)
                    ps.append(data.xpos[self.body_ids].copy())
                    quats.append(data.xquat[self.body_ids].copy())
                p, quat = np.array(ps, dtype=np.float32), np.array(quats, dtype=np.float32)
                info['source_joint_order'] = 'mujoco_sdk'
            if not np.isfinite(p).all() or not np.isfinite(quat).all() or not np.isfinite(joints).all():
                raise ValueError(f'{path}: non-finite motion values')
            info.update(source_fps=fps, target_fps=target_fps, output_frames=len(p))
        R = Rotation.from_quat(quat.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(len(p),14,3,3).astype(np.float32)
        return p, R, joints, info

    def seed(self, source_q):
        columns = dict(zip(self.joints, source_q.T))
        seed = np.tile(np.array(K1.default_q), (len(source_q),1))
        for i, name in enumerate(K1.joint_names):
            if self.kind == 't1':
                lookup = name.removeprefix('A') if name.startswith(('ALeft_', 'ARight_')) else name
                if lookup in columns:
                    seed[:,i] = columns[lookup]
            else:
                side = 'left' if 'Left' in name else 'right'
                part = name.split('_',1)[-1].lower()
                lookup = f'{side}_{part}_joint'
                if 'Elbow_Pitch' in name:
                    lookup = f'{side}_elbow_joint'
                if lookup in columns:
                    seed[:,i] += columns[lookup]
        return seed.astype(np.float32)


class K1Retargeter:
    def __init__(self, device='cuda:0', compile_step=False):
        if ROBOT.name != 'k1':
            raise ValueError('Set SUPERMIMIC_ROBOT=k1 before importing retargeting modules')
        self.device = device
        self.kin = kin = RobotKinematics(device)
        self.model = model = mujoco.MjModel.from_xml_path(str(K1.mjcf_path))
        self.rest = model.qpos0.copy()
        self.rest[:7] = [0,0,0,1,0,0,0]
        qa = [int(model.jnt_qposadr[model.joint(n).id]) for n in K1.joint_names]
        self.rest[qa] = K1.default_q
        data = mujoco.MjData(model)
        data.qpos[:] = self.rest
        mujoco.mj_forward(model,data)
        ids = [model.body(n).id for n in K1.tracked_bodies]
        self.rest_p = data.xpos[ids].astype(np.float32).copy()
        self.rest_R = data.xmat[ids].reshape(-1,3,3).astype(np.float32).copy()
        self.feet = [foot_points(model, n, self.rest) for n in ('left_foot_link','right_foot_link')]
        self.rest_height = -float(sole_height(self.rest_p[None],self.rest_R[None],self.feet).min())
        joint_body = [kin.joint_idx.index(i) for i in range(NUM_J)]
        self.joint_body = torch.tensor(joint_body,device=device)
        self.joint_axes = kin.axes[self.joint_body]
        ancestors = torch.zeros(14,NUM_J,device=device)
        for k, body in enumerate(kin.tracked_idx):
            while body >= 0:
                j = kin.joint_idx[body]
                if j >= 0:
                    ancestors[k,j] = 1
                body = kin.parent[body]
        self.ancestors = ancestors
        self.pos_weight = torch.tensor([0,.5,.4,2,8,.4,2,8,.3,1,3,.3,1,3],device=device) / 0.2
        self.rot_weight = torch.tensor([0,.3,.3,.4,1.5,.3,.4,1.5,.2,.3,.4,.2,.3,.4],device=device)
        self.eye = torch.eye(NUM_J+3,device=device)
        self.xyz_eye = torch.eye(3,device=device)
        self.regularizer = torch.tensor([0.03]*NUM_J+[25.0]*3,device=device)
        self.lo, self.hi = kin.q_lo, kin.q_hi
        self.step = torch.compile(self._step) if compile_step else self._step

    def targets(self, source, positions, rotations):
        """Transfer bone swings and frame rotations using neutral-pose calibration."""
        root_R = rotations[:,0]
        scale = self.rest_height / source.rest_height
        root_p = positions[:,0] * scale
        root_p[:,:2] -= root_p[0,:2].copy()  # Preserve heading; remove arbitrary recording translation.
        target = np.zeros_like(positions)
        target[:,0] = root_p
        for k,parent in enumerate(PARENTS[1:],1):
            neutral = source.rest_p[k] - source.rest_p[parent]
            current = positions[:,k] - positions[:,parent]
            local = np.einsum('nji,nj->ni',root_R,current)
            axis0 = neutral / max(np.linalg.norm(neutral),1e-8)
            axis1 = local / np.maximum(np.linalg.norm(local,axis=-1,keepdims=True),1e-8)
            dot = np.clip((axis0 * axis1).sum(-1),-1,1)
            cross = np.cross(axis0,axis1)
            q = np.concatenate(((1+dot)[:,None],cross),-1)
            antipodal = np.linalg.norm(q,axis=-1) < 1e-6
            if antipodal.any():
                perpendicular = np.cross(axis0,np.eye(3)[np.argmin(np.abs(axis0))])
                perpendicular /= np.linalg.norm(perpendicular)
                q[antipodal] = np.r_[0,perpendicular]
            swing = Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
            bone = self.rest_p[k]-self.rest_p[parent]
            target[:,k] = target[:,parent] + np.einsum('nij,njk,k->ni',root_R,swing,bone)
        rotation_offsets = np.swapaxes(source.rest_R,-1,-2) @ self.rest_R
        target_R = rotations @ rotation_offsets[None]
        return root_p.astype(np.float32), root_R.astype(np.float32), target.astype(np.float32), target_R.astype(np.float32), scale

    def _step(self, q, seed, p, p_seed, R, target_p, target_R):
        zero = torch.zeros_like(p)
        all_p, all_R, _, _ = self.kin.forward(p,R,zero,zero,q,torch.zeros_like(q),all_bodies=True)
        bp, bR = all_p[:,self.kin.tracked_idx], all_R[:,self.kin.tracked_idx]
        jp = all_p[:,self.joint_body]
        axes = (all_R[:,self.joint_body] @ self.joint_axes[...,None]).squeeze(-1)
        jac_p = torch.cross(axes[:,None].expand(-1,14,-1,-1), bp[:,:,None]-jp[:,None],dim=-1)
        jac_p = jac_p * self.ancestors[None,:,:,None]
        jac_r = axes[:,None] * self.ancestors[None,:,:,None]
        Jp = jac_p.transpose(-1,-2) * self.pos_weight[None,:,None,None]
        Jr = jac_r.transpose(-1,-2) * self.rot_weight[None,:,None,None]
        translation = self.xyz_eye[None,None].expand(q.shape[0],14,-1,-1)
        Jp = torch.cat((Jp,translation*self.pos_weight[None,:,None,None]),-1)
        Jr = torch.cat((Jr,torch.zeros_like(translation)),-1)
        J = torch.cat((Jp.flatten(1,2),Jr.flatten(1,2)),1)
        ep = (target_p-bp)*self.pos_weight[None,:,None]
        er = so3_log(target_R @ bR.transpose(-1,-2))*self.rot_weight[None,:,None]
        error = torch.cat((ep.flatten(1),er.flatten(1)),1)
        A = J.transpose(-1,-2) @ J + (0.1+self.regularizer)*self.eye
        deviation = torch.cat((q-seed,p-p_seed),-1)
        rhs = (J.transpose(-1,-2) @ error[...,None]).squeeze(-1) - self.regularizer*deviation
        delta = torch.linalg.solve_ex(A,rhs[...,None],check_errors=False)[0].squeeze(-1)
        q1 = (q+delta[:,:NUM_J].clamp(-0.15,0.15)).clamp(self.lo,self.hi)
        p1 = p_seed+(p+delta[:,NUM_J:].clamp(-0.03,0.03)-p_seed).clamp(-0.2,0.2)
        return q1,p1

    @torch.inference_mode()
    def convert(self, source, positions, rotations, source_q, iterations=20, batch_size=512, ground_mode='feet'):
        from scipy.signal import savgol_filter
        if ground_mode not in {'feet', 'none'}:
            raise ValueError(f'Unknown ground projection: {ground_mode}')
        p,R,tp,tR,scale = self.targets(source,positions,rotations)
        seeds = source.seed(source_q)
        chunks, roots = [], []
        for start in range(0,len(p),batch_size):
            end=min(start+batch_size,len(p))
            count=end-start
            def tensor(a):
                part=a[start:end]
                if count<batch_size:
                    part=np.concatenate((part,np.repeat(part[-1:],batch_size-count,axis=0)))
                return torch.tensor(part,device=self.device)
            seed, pp, RR, tpp, tRR=map(tensor,(seeds,p,R,tp,tR))
            p_seed = pp
            q=seed.clamp(self.lo,self.hi)
            for _ in range(iterations):
                q,pp=self.step(q,seed,pp,p_seed,RR,tpp,tRR)
            chunks.append(q[:count].cpu().numpy())
            roots.append(pp[:count].cpu().numpy())
        q=np.concatenate(chunks)
        old_p = p
        p=np.concatenate(roots)
        max_root_ik_adjustment = float(np.linalg.norm(p-old_p,axis=-1).max())
        if len(q)>=5:
            q=savgol_filter(q,5,2,axis=0).astype(np.float32)
            p=savgol_filter(p,5,2,axis=0).astype(np.float32)
        lo,hi=self.lo.cpu().numpy(),self.hi.cpu().numpy()
        q=np.clip(q,lo,hi)
        # Limit frame-to-frame jumps after independently batched IK solves.
        max_step=np.array([motor.velocity for motor in K1.motors])*0.02*0.8
        before=q.copy()
        for i in range(1,len(q)):
            q[i]=np.clip(q[i],q[i-1]-max_step,q[i-1]+max_step)
        for i in range(len(q)-2,-1,-1):
            q[i]=np.clip(q[i],q[i+1]-max_step,q[i+1]+max_step)
        qt=torch.tensor(q,device=self.device)
        pt=torch.tensor(p,device=self.device);Rt=torch.tensor(R,device=self.device)
        zeros=torch.zeros_like(pt)
        bp,bR,_,_=self.kin.forward(pt,Rt,zeros,zeros,qt,torch.zeros_like(qt))
        bp,bR=bp.cpu().numpy(),bR.cpu().numpy()
        current_sole=sole_height(bp,bR,self.feet)
        source_sole=sole_height(positions,rotations,source.feet)
        baseline=np.quantile(source_sole.min(-1),0.05)
        desired=np.maximum(source_sole.min(-1)-baseline,0)*scale + 0.002
        correction=desired-current_sole.min(-1)
        if len(correction)>=5:
            correction=savgol_filter(correction,5,2)
        correction=np.maximum(correction,0.002-current_sole.min(-1))
        if ground_mode == 'none':
            # Recovery importers project against all collision bodies instead of
            # forcing elevated feet to touch the floor while the torso is down.
            correction=np.zeros_like(correction)
        p[:,2]+=correction
        pose_error=np.linalg.norm(bp-tp,axis=-1)
        root_quat=Rotation.from_matrix(R).as_quat().astype(np.float32)
        csv=np.concatenate((p,root_quat,q),-1)
        metrics={
            'root_scale':float(scale),'position_rmse_m':float(np.sqrt((pose_error**2).mean())),
            'max_root_ik_adjustment_m':max_root_ik_adjustment,
            'foot_position_rmse_m':float(np.sqrt((pose_error[:,[4,7]]**2).mean())),
            'hand_position_rmse_m':float(np.sqrt((pose_error[:,[10,13]]**2).mean())),
            'max_position_error_m':float(pose_error.max()),
            'max_rate_limit_adjustment_rad':float(np.abs(before-q).max()),
            'minimum_sole_height_m':float((current_sole+correction[:,None]).min()),
            'max_joint_speed_rad_s':float((np.abs(np.diff(q,axis=0))*50).max()),
            'max_ground_correction_m':float(np.abs(correction).max()),
        }
        if not np.isfinite(csv).all():
            raise ValueError('Retargeting produced non-finite states')
        return csv,metrics
