"""A trained policy: checkpoint -> actions.

The network sees the robot's state of the last 5 control steps and a point cloud of the part, the fixture and the two fingers, all relative
to the hand. The part's pose comes straight from the simulation.
"""
from __future__ import annotations

import torch

from assembly_policy.rl.nets import RunningNorm, SimBa

from .kinematics import quat_to_mat_t


class Policy(torch.nn.Module):
    def __init__(self, checkpoint, case, device="cuda:0"):
        """checkpoint: a loaded file of checkpoints/; case: one of its tasks."""
        super().__init__()
        k, points, w = checkpoint["tasks"].index(case), checkpoint["points"], checkpoint["weights"]
        shape = {name: points[name][k] if name in ("part", "fixture") else points[name] for name in points}
        for name, x in shape.items():
            self.register_buffer(name, x)
        state, actions = len(w["norm.mean"]), len(checkpoint["std"])
        self.norm, self.actor = RunningNorm(state), SimBa(sum(len(x) for x in shape.values()), state, actions)
        self.load_state_dict(w, strict=False)
        self.std = checkpoint["std"].to(device) if checkpoint["settings"]["sample_actions"] else None
        self.to(device).eval()

    @torch.no_grad()
    def forward(self, o):
        def seen(x):                                                            # world -> hand frame
            return torch.einsum("nji,nkj->nki", o["hand_R"], x - o["hand_p"][:, None])
        n = len(o["part_p"])
        part = torch.einsum("nij,kj->nki", quat_to_mat_t(o["part_q"]), self.part) + o["part_p"][:, None]
        along = torch.tensor([0.0, 1.0, 0.0], device=part.device)              # the fingers open along the hand's y axis
        finger = lambda x, side, k: x[None] + side * along * o["opening"][:, k, None, None]
        cloud = torch.cat([seen(part), seen(self.fixture[None]), finger(self.finger_1, 1, 0), finger(self.finger_2, -1, 1)], 1)
        action = self.actor((10.0 * cloud).reshape(n, -1), self.norm(o["robot"]))
        return action if self.std is None else action + self.std * torch.randn_like(action)
