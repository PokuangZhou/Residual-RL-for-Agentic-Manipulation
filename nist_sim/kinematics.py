"""Batched forward kinematics of the arm (float64, on the GPU), from the joint positions after each control step."""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from assembly_policy.sim.robot import quat_to_mat


class ArmKinematics:
    """A serial chain of hinge and slide joints from the world to a tool site."""

    def __init__(self, m: mujoco.MjModel, joints, tool, device):
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joints]
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, tool)
        bodies = [int(m.jnt_bodyid[j]) for j in jid]
        self.slide = [m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE for j in jid]

        def offset(body, parent):
            """Pose of `body` in `parent`, through the joint-free bodies between them."""
            p, R = np.zeros(3), np.eye(3)
            while body != parent:
                Rb = quat_to_mat(m.body_quat[body])
                p, R = m.body_pos[body] + Rb @ p, Rb @ R
                body = int(m.body_parentid[body])
            return p, R
        steps = [offset(b, a) for a, b in zip([0] + bodies, bodies)]
        p, R = offset(int(m.site_bodyid[site]), bodies[-1])
        f = lambda x: torch.as_tensor(np.array(x, float), device=device)
        self.pos, self.rot = f([s[0] for s in steps]), f([s[1] for s in steps])
        self.anchor, self.axis = f(m.jnt_pos[jid]), f(m.jnt_axis[jid] / np.linalg.norm(m.jnt_axis[jid], axis=1, keepdims=True))
        self.tool_p, self.tool_R = f(p + R @ m.site_pos[site]), f(R @ quat_to_mat(m.site_quat[site]))
        a, K = self.axis, torch.zeros(len(jid), 3, 3, dtype=torch.float64, device=device)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]
        self.K = K - K.transpose(1, 2)

    def __call__(self, q, qd):
        """q, qd: (N, n). Returns the tool's position, rotation matrix, linear and angular velocity in the world frame."""
        q, qd = q.double(), qd.double()
        s, c = torch.sin(q)[..., None, None], torch.cos(q)[..., None, None]
        turn = torch.eye(3, dtype=q.dtype, device=q.device) + s * self.K + (1 - c) * (self.K @ self.K)
        R = torch.eye(3, dtype=q.dtype, device=q.device).expand(len(q), 3, 3)
        p = torch.zeros(len(q), 3, dtype=q.dtype, device=q.device)
        origins, axes = [], []
        for i, slide in enumerate(self.slide):
            p, R = p + R @ self.pos[i], R @ self.rot[i]
            o, a = p + R @ self.anchor[i], R @ self.axis[i]
            origins.append(o), axes.append(a)
            if slide:
                p = p + a * q[:, i:i + 1]
            else:
                R = R @ turn[:, i]
                p = o - R @ self.anchor[i]
        tool = p + R @ self.tool_p
        lin, ang = torch.zeros_like(tool), torch.zeros_like(tool)
        for i, slide in enumerate(self.slide):
            v = qd[:, i:i + 1]
            if slide:
                lin = lin + axes[i] * v
            else:
                lin, ang = lin + torch.linalg.cross(axes[i], tool - origins[i]) * v, ang + axes[i] * v
        return tool, R @ self.tool_R, lin, ang


def mat_to_quat(R):
    """(N, 3, 3) -> (N, 4), w x y z with w >= 0."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    size = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], 1)
    k = size.argmax(1)
    s = torch.sqrt(size.gather(1, k[:, None])[:, 0].clamp_min(1e-300)) * 2
    a, b, c = R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]
    d, e, f = R[:, 0, 1] + R[:, 1, 0], R[:, 0, 2] + R[:, 2, 0], R[:, 1, 2] + R[:, 2, 1]
    q = torch.stack([torch.stack([s / 4, a / s, b / s, c / s], 1), torch.stack([a / s, s / 4, d / s, e / s], 1),
                     torch.stack([b / s, d / s, s / 4, f / s], 1), torch.stack([c / s, e / s, f / s, s / 4], 1)], 1)
    q = q[torch.arange(len(q), device=q.device), k]
    return q * torch.where(q[:, :1] < 0, -1.0, 1.0)


def quat_to_mat_t(q):
    """(N, 4) w x y z -> (N, 3, 3)."""
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))
