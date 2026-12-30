"""One task on the GPU: N copies of the scene, stepped with MuJoCo Warp at 25 Hz control.

`reset` starts episodes, `observe` gives the policy's input, `step` executes one action per copy and says how the episodes ended:
  success    the part is within 1 mm of its assembled pose
  stopped    a safety stop: a joint too fast, the simulation unstable, and for the Dex3 policies also a too large force on the fixture or an
             insertion that did not come from above
  time up    the time limit is over
"""
from __future__ import annotations

import warnings

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from assembly_policy.sim.robot import quat_to_mat
from assembly_policy.sim.tasks import TASKS, scene_pose

from . import warp_patches
from .first_grasp import FirstGrasp, without_spin
from .holes import EntryRule, Hole
from .kinematics import ArmKinematics, mat_to_quat, quat_to_mat_t
from .scene import build_model

HISTORY = 5                      # the policy sees the last 5 control steps of the robot's state
RUNNING, SUCCESS, STOPPED, TIME_UP = 0, 1, 2, 3


@wp.kernel
def _begin(too_fast: wp.array(dtype=int), unstable: wp.array(dtype=int), force: wp.array(dtype=float), overlap: wp.array(dtype=float)):
    w = wp.tid()
    too_fast[w] = 0
    unstable[w] = 0
    force[w] = 0.0
    overlap[w] = 0.0


@wp.kernel
def _check(qvel: wp.array2d(dtype=float), qacc: wp.array2d(dtype=float), dof: wp.array(dtype=int), limit: wp.array(dtype=float), nv: int,
           too_fast: wp.array(dtype=int), unstable: wp.array(dtype=int), force_now: wp.array(dtype=float)):
    w = wp.tid()
    force_now[w] = 0.0
    for i in range(dof.shape[0]):
        if wp.abs(qvel[w, dof[i]]) > limit[i]:
            too_fast[w] = 1
    for j in range(nv):
        v, a = qvel[w, j], qacc[w, j]
        if not (wp.isfinite(v) and wp.isfinite(a)) or wp.abs(v) > 1.0e10 or wp.abs(a) > 1.0e10:
            unstable[w] = 1


@wp.kernel
def _part_on_fixture(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), dist: wp.array(dtype=float), world: wp.array(dtype=int),
                     row: wp.array2d(dtype=int), row_force: wp.array2d(dtype=float), njmax: int, kind: wp.array(dtype=int),
                     force_now: wp.array(dtype=float), overlap: wp.array(dtype=float)):
    """Normal force between part (kind 1) and fixture (kind 2) in this physics step, and their deepest overlap so far."""
    i = wp.tid()
    if i >= nacon[0] or kind[geom[i][0]] + kind[geom[i][1]] != 3:
        return
    w, r = world[i], row[i, 0]
    wp.atomic_max(overlap, w, -dist[i])
    if r >= 0 and r < njmax:
        wp.atomic_add(force_now, w, row_force[w, r])


@wp.kernel
def _keep_largest(force_now: wp.array(dtype=float), force: wp.array(dtype=float)):
    w = wp.tid()
    force[w] = wp.max(force[w], force_now[w])


@wp.kernel
def _fingertip_force(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), world: wp.array(dtype=int), row: wp.array2d(dtype=int),
                     row_force: wp.array2d(dtype=float), njmax: int, kind: wp.array(dtype=int), tip: wp.array2d(dtype=float)):
    """Normal force of the two fingertips (kind 1, 2) on the part (kind -1)."""
    i = wp.tid()
    if i >= nacon[0]:
        return
    a, b, r = kind[geom[i][0]], kind[geom[i][1]], row[i, 0]
    if wp.min(a, b) == -1 and wp.max(a, b) >= 1 and r >= 0 and r < njmax:
        wp.atomic_add(tip, world[i], wp.max(a, b) - 1, row_force[world[i], r])


class Simulation:
    def __init__(self, robot, task, case, settings, starts, n, device="cuda:0"):
        """robot: from robots.make_robot; task: "P12"; case: the task's name in the checkpoint ("P12", "P12-left"); starts: (S, nq + nv)."""
        self.robot, self.task, self.n, self.settings = robot, task, n, settings
        self.device = dev = torch.device(device)
        wp.init()
        torch.cuda.synchronize(dev)              # torch and Warp share one GPU queue, so their work stays in order
        torch.cuda.set_stream(torch.cuda.ExternalStream(wp.get_stream(device).cuda_stream, device=dev))
        warp_patches.fix_free_bodies()
        warp_patches.clean_box_contacts(settings.get("clean_box_contacts", False))
        m = self.model = build_model(robot, task)
        gears = TASKS[task].family == "gear"
        contacts, rows, convex = (192, 1200, 96) if gears else (robot.contacts_per_world, 800, 96)
        with wp.ScopedDevice(device), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="MULTICCD")               # one contact point is enough for a gear on its shaft
            self.wm = mjw.put_model(m)
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            self.wd = mjw.put_data(m, d, nworld=n, nconmax=contacts, njmax=rows, nccdmax=convex)
        self._indices(m)
        self._goal(m)
        self.kinematics = ArmKinematics(m, robot.joints, robot.tcp, dev)
        t = lambda x: torch.as_tensor(np.asarray(x), device=dev)
        self.starts = t(np.asarray(starts, np.float32))
        self.substeps = round(settings["control_dt"] / m.opt.timestep)
        self.limit = round(settings["episode_s"] / settings["control_dt"])
        self.scale, self.cap = t(np.array(settings["action_scale"])), t(robot.action_cap)
        self.hand_open = t(np.asarray(robot.hand_targets(robot.finger_open), np.float32))
        self.hand_closed = t(np.asarray(robot.hand_targets(None), np.float32))
        # what the Dex3 policies need on top
        self.max_force, self.max_overlap = settings.get("max_fixture_force"), settings.get("max_fixture_overlap")
        self.hole = Hole(m, task, dev) if self.max_overlap else None
        self.entry = EntryRule(n, dev) if self.max_overlap else None
        self.first_grasp = FirstGrasp(n, robot, self.hole, settings["shown_side"], case, dev) if "shown_side" in settings else None
        # state of the episodes
        d = self.wd
        self.qpos, self.qvel, self.ctrl, self.warmstart = (wp.to_torch(x) for x in (d.qpos, d.qvel, d.ctrl, d.qacc_warmstart))
        self.overflow = wp.to_torch(d.overflow)
        self.t = torch.zeros(n, dtype=torch.long, device=dev)
        self.closed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last_action = torch.zeros(n, len(self.arm_q) + 1, device=dev)
        self._compile()

    # ------------------------------------------------------------------ set-up
    def _indices(self, m):
        obj = mujoco.mjtObj
        t = lambda x: torch.as_tensor(np.array(x), dtype=torch.long, device=self.device)
        joint = lambda names: [mujoco.mj_name2id(m, obj.mjOBJ_JOINT, j) for j in names]
        servo = lambda names: t([mujoco.mj_name2id(m, obj.mjOBJ_ACTUATOR, a) for a in names])
        r = self.robot
        arm, hand, idle = joint(r.joints), joint(r.hand_joints), joint(r.idle_actuators.values())
        self.arm_q, self.arm_v, self.hand_q, self.idle_q = t(m.jnt_qposadr[arm]), t(m.jnt_dofadr[arm]), t(m.jnt_qposadr[hand]), t(m.jnt_qposadr[idle])
        self.arm_u, self.hand_u, self.idle_u = servo(r.actuators), servo(r.hand_actuators), servo(r.idle_actuators)
        span = np.array([r.joint_range.get(j, m.jnt_range[i]) for j, i in zip(r.joints, arm)])
        self.low, self.high = (torch.as_tensor(x, device=self.device) for x in span.T.copy())
        free = mujoco.mj_name2id(m, obj.mjOBJ_JOINT, "part_free")
        self.part = int(m.jnt_qposadr[free])                                   # qpos[part:part + 7]: position and quaternion of the part
        body = [mujoco.mj_id2name(m, obj.mjOBJ_BODY, b) for b in m.geom_bodyid]
        i32, f32 = lambda x: wp.array(np.array(x, np.int32), dtype=int, device=str(self.device)), lambda x: wp.array(np.array(x, np.float32), dtype=float, device=str(self.device))
        self._part_fixture = i32([{"part": 1, "fixture": 2}.get(b, 0) for b in body])
        self._part_tips = i32([-1 if b == "part" else 1 + r.pads.index(b) if b in r.pads else 0 for b in body]) if r.pads else None
        watched = joint(r.speed_limits)
        self._watched, self._speed_limit = i32(m.jnt_dofadr[watched]), f32(list(r.speed_limits.values()))

    def _goal(self, m):
        """Key points of the part and where they are when it is assembled. Rods and pegs may also be seated turned by half a turn about any
        axis that maps their shape onto itself."""
        t = TASKS[self.task]
        keys = np.array(t.keypoints, float)
        sets = [keys] + [(keys - c) @ R.T + c for R, c in _half_turns(m)]
        p, q = scene_pose(t.part_scene)
        f = lambda x: torch.as_tensor(x, device=self.device)
        self.keys, self.goal = f(np.stack(sets)), f(p + keys @ quat_to_mat(q).T)

    def _compile(self):
        """Record one control step as a GPU program."""
        n, dev, m, d, c = self.n, str(self.device), self.wm, self.wd, self.wd.contact
        f, i = (lambda: wp.zeros(n, dtype=float, device=dev)), (lambda: wp.zeros(n, dtype=int, device=dev))
        fast, unstable, force, now, overlap, tips = i(), i(), f(), f(), f(), wp.zeros((n, 2), dtype=float, device=dev)

        def control_step():
            wp.launch(_begin, n, [fast, unstable, force, overlap])
            for _ in range(self.substeps):
                mjw.step(m, d)
                wp.launch(_check, n, [d.qvel, d.qacc, self._watched, self._speed_limit, self.model.nv, fast, unstable, now])
                if self.max_force:
                    wp.launch(_part_on_fixture, d.naconmax, [d.nacon, c.geom, c.dist, c.worldid, c.efc_address, d.efc.force, d.njmax, self._part_fixture, now, overlap])
                    wp.launch(_keep_largest, n, [now, force])
            if self._part_tips is not None:
                tips.zero_()
                wp.launch(_fingertip_force, d.naconmax, [d.nacon, c.geom, c.worldid, c.efc_address, d.efc.force, d.njmax, self._part_tips, tips])

        self.reset(np.zeros(n, int))
        with wp.ScopedDevice(dev):
            control_step()                       # loads all kernels before the recording
            with wp.ScopedCapture() as capture:
                control_step()
        self._program = capture.graph
        self.too_fast, self.unstable, self.force, self.overlap, self.tips = (wp.to_torch(x) for x in (fast, unstable, force, overlap, tips))

    # ------------------------------------------------------------------ episodes
    def reset(self, which):
        """Start all copies: which[i] is the number of the start state of copy i."""
        s = self.starts[torch.as_tensor(which, device=self.device)]
        nq = self.model.nq
        self.qpos[:], self.qvel[:], self.warmstart[:] = s[:, :nq], s[:, nq:], 0.0
        self.overflow.zero_()
        self.t[:], self.last_action[:] = 0, 0.0
        self.ctrl[:, self.idle_u] = self.qpos[:, self.idle_q]                  # the other arm keeps its pose, its hand stays closed
        if hasattr(self.robot, "idle_hand"):
            u = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in self.robot.idle_hand]
            self.ctrl[:, u] = torch.as_tensor(self.robot.idle_hand_targets(), dtype=torch.float32, device=self.device)
        self.closed = self._opening().mean(1) <= round(0.9 * self.robot.finger_open, 6)
        if self.entry:
            self.entry.reset(*self.hole.corners(*self._part()))
        if self.first_grasp:
            self.first_grasp.reset(self._part()[1])
        self.history = self._robot_state()[:, None].repeat(1, HISTORY, 1)

    def _part(self):
        return self.qpos[:, self.part:self.part + 3], self.qpos[:, self.part + 3:self.part + 7]

    def _opening(self):
        return self.robot.openings(self.qpos[:, self.hand_q].double())

    def _robot_state(self):
        q, qd = self.qpos[:, self.arm_q], self.qvel[:, self.arm_v]
        self.hand_p, self.hand_R, lin, ang = self.kinematics(q, qd)
        quat = mat_to_quat(self.hand_R)
        quat = quat * torch.where(quat[:, 1:2] < 0, -1.0, 1.0)
        return torch.cat([self.hand_p, quat, lin, ang, q.double(), self._opening(), self.last_action.double()], 1).float()

    def observe(self):
        p, q = (x.clone() for x in self._part())
        if self.first_grasp:
            p, q = self.first_grasp.shown(p, q)
        if self.settings.get("hide_spin"):
            q = without_spin(q, self.hand_R.float())
        return dict(robot=self.history.reshape(self.n, -1), hand_p=self.hand_p.float(), hand_R=self.hand_R.float(), part_p=p, part_q=q, opening=self._opening().float())

    def step(self, action):
        """Returns the outcome per copy: RUNNING, SUCCESS, STOPPED or TIME_UP."""
        a = action.double()
        grip, dead = a[:, -1], self.settings["grip_deadband"]
        self.closed = torch.where(grip > dead, False, torch.where(grip < -dead, True, self.closed))
        q = self.qpos[:, self.arm_q].double()
        self.ctrl[:, self.arm_u] = torch.clamp(q + self.scale * torch.clamp(a[:, :-1], -self.cap, self.cap), self.low, self.high).float()
        opened = self.first_grasp.open_targets() if self.first_grasp else self.hand_open
        self.ctrl[:, self.hand_u] = torch.where(self.closed[:, None], self.hand_closed, opened)
        wp.capture_launch(self._program)
        self.t += 1
        bad = self.unstable.bool() | (self.overflow != 0) | ~torch.isfinite(self.qpos).all(1) | (self.qpos.abs() > 1e10).any(1)
        self.overflow.zero_()
        if bad.any():
            nq = self.model.nq
            self.qpos[bad], self.qvel[bad], self.warmstart[bad] = self.starts[0, :nq], self.starts[0, nq:], 0.0
        near = self.distance() < self.settings["success_distance"]
        stop = bad | self.too_fast.bool()
        if self.max_force:
            stop = stop | (self.force > self.max_force)
        if self.entry:
            stop = stop | self.entry.update(*self.hole.corners(*self._part()), self.overlap > self.max_overlap, near)
        self.last_action = action.float().clone()
        state = self._robot_state()
        if self.first_grasp:
            self.first_grasp.update(self.closed, self.tips, self._opening(), self.hand_p, self.hand_R, self._part()[1])
        self.history = torch.cat([self.history[:, 1:], state[:, None]], 1)
        return torch.where(stop, STOPPED, torch.where(near, SUCCESS, torch.where(self.t >= self.limit, TIME_UP, RUNNING)))

    def distance(self):
        """Largest distance of a key point of the part from its assembled position (m)."""
        p, q = self._part()
        x = p.double()[:, None, None] + torch.einsum("nij,skj->nski", quat_to_mat_t(q.double()), self.keys)
        return (x - self.goal).norm(dim=3).amax(2).amin(1)


def _half_turns(m, tol=2e-5):
    """[(R, c)]: half turns about the part's axes, through the centre c of its shape, that map the collision shape onto itself."""
    body, points = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "part"), []
    for g in np.nonzero(m.geom_bodyid == body)[0]:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        else:                                                                   # a box
            v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
        points.append(v @ quat_to_mat(m.geom_quat[g]).T + m.geom_pos[g])
    P = np.concatenate(points)
    c = (P.min(0) + P.max(0)) / 2
    farthest = lambda A, B: max(np.sqrt(((A[i:i + 256, None] - B[None]) ** 2).sum(-1)).min(1).max() for i in range(0, len(A), 256))
    turned = [(R, (P - c) @ R.T + c) for R in (np.diag([1.0, -1, -1]), np.diag([-1.0, 1, -1]), np.diag([-1.0, -1, 1]))]
    return [(R, c) for R, Q in turned if farthest(Q, P) <= tol and farthest(P, Q) <= tol]
