"""The two robots: joint names, limits, the gripper command, and the model that goes into the task scene.

Every action is one joint increment per arm joint plus a gripper value (above +deadband: open, below -deadband: close, in between: as
before). `Robot` holds what the simulator needs to turn that into servo targets.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


class Rebot:
    """reBot Arm B601-DM: 6 joints and a parallel gripper."""
    title = "reBot B601-DM"
    joints = [f"joint{i}" for i in range(1, 7)]
    actuators = [f"actuator{i}" for i in range(1, 7)]
    speed_limits = {f"joint{i}": v for i, v in enumerate((2.175, 2.175, 2.175, 2.61, 2.61, 2.61), 1)}      # rad/s, safety stop
    action_cap = np.full(6, np.inf)
    joint_range = {}
    tcp = "tcp"
    hand_joints = ["finger_joint1", "finger_joint2"]
    hand_actuators = ["actuator7"]
    finger_open = 0.04                       # m per finger
    idle_actuators = {}                      # servo -> joint of an arm that is not used
    pads = None
    contacts_per_world = 96

    def hand_targets(self, opening):
        """Servo targets of the hand for an opening per finger (m); None: closed."""
        return np.array([-0.01 if opening is None else opening])

    def openings(self, q):
        """(N, 2) finger openings (m) from the hand joints (N, 2)."""
        return q

    def elements(self, physics, visual):
        from .rebot_model import elements
        return elements(physics, visual)


class R1D:
    """Unitree R1D with two Dex3-1 hands. One arm works (with the lift and the waist, 9 joints), the other one keeps its pose.
    The thumb and the index finger act as a two-finger gripper; the middle finger stays straight."""
    title = "Unitree R1D with Dex3-1 hand"
    model = ROOT / "assets/r1d_dex3/r1d_dex3.xml"
    action_cap = np.array([2.2] + [np.inf] * 8)
    finger_open = 0.024
    contacts_per_world = 160
    HAND = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
    # pinch posture for an opening per finger (m): thumb_0, thumb_1, thumb_2, index_0, index_1 of the right hand (rad)
    OPENING = np.array([-0.012, -0.009, -0.006, -0.003, 0.0, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.014, 0.016, 0.018, 0.020, 0.024])
    POSTURE = np.array([
        (-0.4486, -0.8321, -0.2292, 1.0651, 1.0197), (-0.4511, -0.7757, -0.2862, 1.0293, 1.0018),
        (-0.4804, -0.7604, -0.2617, 0.9656, 1.0538), (-0.4940, -0.6962, -0.3340, 0.9122, 1.0817),
        (-0.5113, -0.6032, -0.4613, 0.8589, 1.1151), (-0.5237, -0.5503, -0.5277, 0.8244, 1.1347),
        (-0.5367, -0.5018, -0.5846, 0.7906, 1.1523), (-0.5536, -0.4597, -0.6302, 0.7742, 1.1315),
        (-0.5764, -0.4448, -0.6183, 0.7419, 1.1454), (-0.5920, -0.4031, -0.6609, 0.7105, 1.1574),
        (-0.6086, -0.3636, -0.6989, 0.6798, 1.1674), (-0.6237, -0.3240, -0.7354, 0.6677, 1.1393),
        (-0.6591, -0.3206, -0.7052, 0.6391, 1.1449), (-0.6780, -0.2844, -0.7353, 0.6295, 1.1124),
        (-0.7061, -0.2759, -0.7105, 0.6210, 1.0776), (-0.7604, -0.2379, -0.7030, 0.5889, 1.0388)])
    CLOSED = (-0.5184, -0.5650, -0.6449, 0.8697, 1.1819)      # both fingertips squeeze along the closing direction
    IDLE = 0.002                                              # opening of the hand that is not used (m)

    def __init__(self, arm="right"):
        self.arm, self.left = arm, arm == "left"
        p, o = ("l_", "") if self.left else ("", "l_")        # name prefix of the working arm and of the other one
        chain = lambda pre, s: [f"{s}1", f"{s}2"] + [f"{pre}{s}{i}" for i in range(3, 10)]
        self.joints, self.actuators, self.tcp = chain(p, "joint"), chain(p, "actuator"), p + "tcp"
        self.hand_joints = [f"{p}{j}_joint" for j in self.HAND]
        self.hand_actuators = [f"{p}hand_act{i}" for i in range(1, 8)]
        self.pads = (p + "index_1_link", p + "thumb_2_link")                      # the two fingertips
        # both arms are watched: lift (m/s), waist, shoulder to wrist (rad/s)
        arm_speed = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
        self.speed_limits = {"joint1": 0.08, "joint2": 2.175, **{f"{q}joint{i}": v for q in ("", "l_") for i, v in enumerate(arm_speed, 3)}}
        self.joint_range = {"joint2": (-0.70, 0.35) if self.left else (-0.35, 0.70)}      # the waist turns less far towards the back
        self.idle_actuators = {f"{o}actuator{i}": f"{o}joint{i}" for i in range(3, 10)}
        self.idle_hand = [f"{o}hand_act{i}" for i in range(1, 8)]
        self.mirror = np.array([1.0, -1, -1, -1, -1, -1, -1])                     # left hand joint = mirror * right hand joint

    def _hand(self, five, left):
        q = np.array([*five, 0.0, 0.0])
        return q * self.mirror if left else q

    def hand_targets(self, opening, left=None):
        five = self.CLOSED if opening is None else [np.interp(opening, self.OPENING, c) for c in self.POSTURE.T]
        return self._hand(five, self.left if left is None else left)

    def idle_hand_targets(self):
        return self.hand_targets(self.IDLE, not self.left)

    def openings(self, q):
        """(N, 2): index and thumb opening, read from the thumb_1 and index_0 joints."""
        if self.left:
            q = q * torch.as_tensor(self.mirror, dtype=q.dtype, device=q.device)
        t = lambda v: torch.as_tensor(np.ascontiguousarray(v), dtype=q.dtype, device=q.device)

        def interp(x, xp, fp):
            x = x.contiguous().clamp(xp[0], xp[-1])
            i = torch.searchsorted(xp, x).clamp(1, len(xp) - 1)
            return fp[i - 1] + (x - xp[i - 1]) / (xp[i] - xp[i - 1]) * (fp[i] - fp[i - 1])
        thumb = interp(q[:, 1], t(self.POSTURE[:, 1]), t(self.OPENING))
        index = interp(-q[:, 3], t(-self.POSTURE[:, 3]), t(self.OPENING))
        return torch.stack([index, thumb], 1)

    def elements(self, physics, visual):
        """The robot's parts of the scene: {section: elements}. Without `visual` the shapes that never touch anything are left out."""
        root = ET.parse(self.model).getroot()
        base = root.find("worldbody/body")
        if not visual:
            for b in base.iter("body"):
                for g in [g for g in b.findall("geom") if g.get("group") == "2"]:
                    b.remove(g)
        used = {g.get("mesh") for g in base.iter("geom")}
        meshes = [m for m in root.find("asset") if m.get("name") in used]
        for m in meshes:
            m.set("file", str(self.model.parent / "meshes" / m.get("file")))
        return dict(asset=meshes, worldbody=[base], actuator=list(root.find("actuator")), contact=list(root.find("contact")))


def make_robot(name, arm="right"):
    return R1D(arm) if name == "r1d_dex3" else Rebot()
