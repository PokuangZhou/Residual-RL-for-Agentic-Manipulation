"""Where a square peg or a round rod is relative to its hole, and which insertions do not count (used for the Dex3 policies).

A part may only get into its hole from above. An insertion is invalid if the part overlapped the fixture by more than the limit shortly
before it entered or while it is inside, or if it came in through a side wall.
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from assembly_policy.sim.robot import quat_to_mat
from assembly_policy.sim.tasks import TASKS, scene_pose

from .kinematics import quat_to_mat_t

INSIDE_DEPTH, INSIDE_TOL = 1e-3, 5e-4     # m: inside = the whole lower end this far down, no corner further than this over the wall
OUTSIDE = 1e-3                            # m: a corner this far down and this far over the wall is beside the hole
ENTRY_WINDOW = 5                          # control steps before the entry in which the overlap counts
BOX, MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH


class Hole:
    """Sizes read from the compiled scene. Hole frame: origin at the seated part, z along the hole."""

    def __init__(self, m, task, device):
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        geoms = lambda body: [g for g in range(m.ngeom) if m.geom_bodyid[g] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)]
        p, q = scene_pose(TASKS[task].part_scene)
        R = quat_to_mat(q)
        self.round = TASKS[task].family == "rod"
        (part,), walls, top = geoms("part"), ([], []), []
        for g in geoms("fixture"):                                              # boxes around the hole
            assert m.geom_type[g] == BOX
            c, G = R.T @ (d.geom_xpos[g] - p), R.T @ d.geom_xmat[g].reshape(3, 3)
            s = m.geom_size[g]
            if self.round:
                gap = np.linalg.norm(np.maximum(np.abs(G[:, :2].T @ -c) - s[:2], 0))        # from the hole's axis to the box
                if gap > 1e-6:                                                  # (else: the closed bottom)
                    walls[0].append(gap), walls[1].append(gap), top.append(c[2] + s[2])
            else:
                h = np.abs(G) @ s
                top.append(c[2] + h[2])
                for ax in (0, 1):
                    if abs(c[ax]) > h[ax]:
                        walls[ax].append(abs(c[ax]) - h[ax])
        if self.round:                                                          # the rod: radius and ends of its mesh
            assert m.geom_type[part] == MESH
            k = m.geom_dataid[part]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ quat_to_mat(m.geom_quat[part]).T + m.geom_pos[part]
            r, lo, hi = np.hypot(v[:, 0], v[:, 1]).max(), v[:, 2].min(), v[:, 2].max()
            centre, turn, size = np.array([0, 0, (lo + hi) / 2]), np.eye(3), np.array([r, r, (hi - lo) / 2])
            a = np.arange(16) * (2 * np.pi / 16)
            rim = np.stack([np.cos(a), np.sin(a)], 1)
        else:
            assert m.geom_type[part] == BOX
            centre, turn, size = m.geom_pos[part], quat_to_mat(m.geom_quat[part]), m.geom_size[part]
            rim = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        f = lambda x: torch.as_tensor(np.array(x, float), device=device)
        self.p, self.R, self.half, self.top = f(p), f(R), f([min(walls[0]), min(walls[1])]), float(max(top))
        self.centre, self.turn, self.size, self.rim = f(centre), f(turn), f(size), f(rim)       # part: centre, axes, half sizes, points of its end

    def corners(self, part_p, part_q):
        """Points on the edge of the part's lower end, (N, K) each: depth below the entry (m), distance over the hole's wall (m)."""
        Rp = quat_to_mat_t(part_q.double())
        c = (part_p.double() + Rp @ self.centre - self.p) @ self.R
        R = self.R.T @ Rp @ self.turn
        z = R[:, :, 2] * self.size[2]
        end = c - z * torch.where(z[:, 2:3] < 0, -1.0, 1.0)
        w = self.rim * self.size[:2]
        x = end[:, None] + w[None, :, :1] * R[:, None, :, 0] + w[None, :, 1:] * R[:, None, :, 1]
        over = x[..., :2].norm(dim=2) - self.half[0] if self.round else (x[..., :2].abs() - self.half).amax(2)
        return self.top - x[..., 2], over


def is_inside(depth, over):
    return (depth.amin(1) >= INSIDE_DEPTH) & (over.amax(1) <= INSIDE_TOL)


class EntryRule:
    """Finds invalid insertions; `update` once per control step."""

    def __init__(self, n, device):
        self.age = torch.zeros(n, dtype=torch.long, device=device)              # control steps since the last overlap over the limit
        self.was_in = torch.zeros(n, dtype=torch.bool, device=device)
        self.beside = torch.zeros(n, dtype=torch.bool, device=device)

    def reset(self, depth, over):
        self.age[:] = 1 << 30
        self.was_in = is_inside(depth, over)
        self.beside = ((depth > OUTSIDE) & (over > OUTSIDE)).any(1)

    def update(self, depth, over, overlap, assembled):
        self.age += 1
        self.age[overlap] = 0
        into = is_inside(depth, over) | assembled
        enters = into & ~self.was_in
        self.beside &= depth.amax(1) > OUTSIDE                                  # lifted above the fixture again
        through_wall = enters & self.beside
        pressed_in = into & ((self.age == 0) | (enters & (self.age < ENTRY_WINDOW)))
        self.beside |= ((depth > OUTSIDE) & (over > OUTSIDE)).any(1)
        self.beside &= ~into
        self.was_in = into
        return through_wall | pressed_in
