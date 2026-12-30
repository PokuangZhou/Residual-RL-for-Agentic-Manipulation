"""Two rules that belong to the Dex3 policies: how far the hand opens, and which way round the policy is shown the part.

Opening. Until the first stable grasp of an episode the open hand is only 3 mm per finger wider than the part; after it the hand opens fully.
A grasp is stable when the closed hand presses on something with both fingertips and has the width of this part, for 8 control steps in a row
in which the hand moves by at least 2 cm.

Shown side. A square peg looks the same after half a turn about any of its axes, a rod after being turned end over end. The policy is shown
the version it knows: at the start chosen from how the part lies, at the first stable grasp from how the hand holds it (the end the fingers
point to goes into the hole). The simulated part itself is never changed.
"""
from __future__ import annotations

import torch

from .kinematics import mat_to_quat, quat_to_mat_t

CLEARANCE = 0.003        # m per finger
WIDTH_TOL = 0.0015       # m per finger
MIN_FORCE = 0.5          # N per fingertip
HOLD_STEPS, MOVE = 8, 0.020


class FirstGrasp:
    def __init__(self, n, robot, hole, tables, case, device):
        self.size, self.centre, self.round, self.left = hole.size, hole.centre, hole.round, robot.left
        narrow, wide = float(hole.size[:2].min()), float(hole.size[:2].max())
        self.width = narrow - WIDTH_TOL, wide + WIDTH_TOL
        f = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.open_narrow, self.open_full = f(robot.hand_targets(wide + CLEARANCE)), f(robot.hand_targets(robot.finger_open))
        self.grasped = torch.zeros(n, dtype=torch.bool, device=device)
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.turn = torch.zeros(n, dtype=torch.long, device=device)             # half turn the policy is shown: 0 none, 1 x, 2 y, 3 z
        self.hand0 = torch.zeros(n, 3, dtype=torch.float64, device=device)      # hand position when the grasp began
        self.HALF_TURNS = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float64, device=device)
        # tables from the checkpoint: [lying / gripped across the narrow side, the wide side]
        start, grasp = tables["start"].get(case, {}), tables["grasp"].get(case, {})
        self.start = torch.tensor([start.get(k, [0, 0]) for k in ("narrow", "wide")], dtype=torch.float64, device=device)      # direction (deg), sign
        self.quarter = torch.tensor([[grasp.get(k + s, -1) for s in "-+"] for k in ("narrow", "wide")], device=device)

    def reset(self, part_q):
        self.grasped[:], self.count[:] = False, 0
        self.turn = self._turn_at_start(quat_to_mat_t(part_q.double()))

    def open_targets(self):
        return torch.where(self.grasped[:, None], self.open_full, self.open_narrow)

    def update(self, closed, force, opening, hand_p, hand_R, part_q):
        """After each control step. closed: the hand is commanded closed; force: (N, 2) N; opening: (N, 2) m."""
        w = opening.mean(1)
        ok = closed & (force > MIN_FORCE).all(1) & (w > self.width[0]) & (w < self.width[1])
        self.hand0 = torch.where((ok & (self.count > 0))[:, None], self.hand0, hand_p)
        self.count = torch.where(ok, self.count + 1, 0)
        new = ~self.grasped & (self.count >= HOLD_STEPS) & ((hand_p - self.hand0).norm(dim=1) >= MOVE)
        self.grasped |= new
        if new.any():
            R = quat_to_mat_t(part_q[new].double()).transpose(1, 2) @ hand_R[new]              # the hand in the part's frame
            self.turn[new] = self._turn_in_hand(R)

    def _turn_at_start(self, R):
        if self.round:
            a, end = torch.deg2rad(self.start[1, 0]), -R[:, :2, 2]
            return ((self.start[1, 1] != 0) & (end[:, 0] * torch.cos(a) + end[:, 1] * torch.sin(a) < 0)).long()
        wide = (R[:, 2, 1].abs() >= R[:, 2, 0].abs()).long()                    # the side the peg lies on
        r = self.start[wide]
        a = torch.deg2rad(r[:, 0])[:, None]
        turned = R[:, None] * self.HALF_TURNS[None, :, None, :]
        end = -turned[:, :, :2, 2]
        up = torch.where(wide.bool()[:, None], turned[:, :, 2, 1], turned[:, :, 2, 0])
        score = 10 * torch.sign(end[..., 0] * torch.cos(a) + end[..., 1] * torch.sin(a)) + r[:, 1:2] * up
        return torch.where(r[:, 1] == 0, 0, score.argmax(1))

    def _turn_in_hand(self, R):
        if self.round:
            return (R[:, 2, 2] > 0).long()
        side = -1.0 if self.left else 1.0
        wide = (R[:, 0, 1].abs() >= R[:, 1, 1].abs()).long()
        best, turn = torch.full((len(R),), -1e9, dtype=torch.float64, device=R.device), torch.zeros(len(R), dtype=torch.long, device=R.device)
        for j in range(4):
            Rj = self.HALF_TURNS[j][None, :, None] * R
            down = -Rj[:, 2]                                                    # the end that goes into the hole, in the hand's axes
            quarter = (torch.rad2deg(torch.atan2(Rj[:, 1, 1], Rj[:, 0, 1])) / 90).round().long() % 4
            want = self.quarter[wide, (side * down[:, 0] > 0).long()]
            score = 10.0 * down[:, 2] + torch.where(want < 0, 0.5 * (j == 0), (quarter == want).double()) + 1e-3 * (j == 0)
            better = score > best
            best, turn = torch.where(better, score, best), torch.where(better, j, turn)
        return turn

    def shown(self, p, q):
        """The part's pose as the policy sees it."""
        i = (self.turn > 0).nonzero()[:, 0]
        if len(i):
            R, D = quat_to_mat_t(q[i].double()), self.HALF_TURNS[self.turn[i]]
            p, q = p.clone(), q.clone()
            p[i] = (p[i].double() + torch.einsum("nij,nj->ni", R, self.centre - D * self.centre)).to(p.dtype)
            q[i] = mat_to_quat(R * D[:, None, :]).to(q.dtype)
        return p, q


def without_spin(part_q, hand_R):
    """A rod's rotation about its own axis means nothing: replace it by one that follows the hand's closing direction."""
    z = quat_to_mat_t(part_q)[:, :, 2]
    y, a = hand_R[:, :, 1], hand_R[:, :, 2]
    across = lambda v: v - (v * z).sum(1, keepdim=True) * z
    x = across(y)
    x = torch.where(x.norm(dim=1, keepdim=True) > 1e-3, x, across(a))
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
    return mat_to_quat(torch.stack([x, torch.linalg.cross(z, x), z], 2))
