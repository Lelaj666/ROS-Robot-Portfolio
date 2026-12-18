"""Differentiable robot forward kinematics in torch, built from the compiled MJCF.

The same FK computes tracked-body poses and velocities for the reference motion, for logged
simulator states, and for world-model predictions, so the analytic reward head matches the
reward the simulator transitions are labeled with.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .robot_spec import ROBOT
from .rotations import axis_angle_to_mat, quat_to_mat


class RobotKinematics:
    def __init__(self, device: str, tracked=None, mjcf_path=None):
        m = mujoco.MjModel.from_xml_path(str(mjcf_path or ROBOT.mjcf_path))
        tracked = ROBOT.tracked_bodies if tracked is None else tracked
        self.device = device
        self.joint_names = list(ROBOT.joint_names)
        self.num_joints = len(self.joint_names)
        jname_to_idx = {n: i for i, n in enumerate(self.joint_names)}
        actual = {m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE}
        if actual != set(jname_to_idx):
            raise ValueError(f"{ROBOT.name} joint mismatch: missing {set(jname_to_idx) - actual}, extra {actual - set(jname_to_idx)}")
        # Keep fixed bodies too, so fixed visual/end-effector frames remain available.
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            nj = int(m.body_jntnum[b])
            jid = int(m.body_jntadr[b])
            if nj == 1 and m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                if name != ROBOT.root_body:
                    raise ValueError(f"Unexpected free root {name!r}")
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pb = int(m.body_parentid[b])
                if pb not in mj_to_local:
                    raise ValueError(f"Body {name!r} is outside the floating robot root")
                parent.append(mj_to_local[pb])
                if nj > 1 or (nj == 1 and m.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE):
                    raise ValueError(f"Only fixed links and one hinge per body are supported: {name}")
                if nj and np.linalg.norm(m.jnt_pos[jid]) > 1e-7:
                    raise ValueError(f"Hinge must be at the body origin: {name}")
                joint_idx.append(jname_to_idx[m.joint(jid).name] if nj else -2)
            axes.append(m.jnt_axis[jid].copy() if nj else np.zeros(3))
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in tracked]
        self.num_bodies = len(bodies)
        # Joint limits in policy/CSV order.
        lo, hi = np.zeros(self.num_joints), np.zeros(self.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root (pelvis) position (B,3), rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: joint positions/velocities (B, num_joints) in policy/CSV order.
        """
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + (Rp @ self.off_p[i].unsqueeze(-1)).squeeze(-1)
            R_off = Rp @ self.off_R[i]
            if j < 0:  # fixed link
                Ri, wi = R_off, W[par]
            else:
                Ri = R_off @ axis_angle_to_mat(self.axes[i], q[..., j])
                axis_w = (R_off @ self.axes[i].unsqueeze(-1)).squeeze(-1)
                wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )


G1Kinematics = RobotKinematics  # compatibility with the original scripts
