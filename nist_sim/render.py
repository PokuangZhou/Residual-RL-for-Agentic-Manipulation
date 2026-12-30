"""Showing an episode: a live window, or a video with an outside view and a close-up side by side."""
from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np
from assembly_policy.sim.tasks import TASKS, scene_pose

from .scene import build_model


def _camera(look, distance, azimuth, elevation):
    c = mujoco.MjvCamera()
    c.lookat[:] = look
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


class Window:
    """The MuJoCo viewer; drag to turn, scroll to zoom."""

    def __init__(self, robot, task):
        self.model = build_model(robot, task, visual=True)
        self.data = mujoco.MjData(self.model)
        self.view = mujoco.viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False)
        c = _camera((0.48, 0.0, 0.10), 1.1, 205 if getattr(robot, "left", False) else 155, -24)
        with self.view.lock():
            self.view.cam.lookat[:], self.view.cam.distance = c.lookat, c.distance
            self.view.cam.azimuth, self.view.cam.elevation = c.azimuth, c.elevation
        self.clock = 0.0

    @property
    def open(self):
        return self.view.is_running()

    def show(self, qpos, dt):
        """Show one state, not faster than real time."""
        time.sleep(max(0.0, self.clock + dt - time.perf_counter()))
        self.clock = time.perf_counter()
        with self.view.lock():
            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.data)
        self.view.sync()


def video(path, robot, task, states, dt, title, result, width=960, height=720):
    """states: (T, nq), one per control step. Real time, 50 frames per second."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    m = build_model(robot, task, visual=True)
    d, screen = mujoco.MjData(m), mujoco.Renderer(m, height, width)
    tool = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, robot.tcp)
    part, left = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "part_free")]), getattr(robot, "left", False)
    hands = []
    for q in states[::5]:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        hands.append(d.site_xpos[tool].copy())
    scene = np.concatenate([hands, states[::5, part:part + 3], scene_pose(TASKS[task].fixture_scene)[0][None]])
    low, high = scene.min(0), scene.max(0)
    outside = _camera((low + high) / 2 + [0, 0, 0.03], np.clip(1.7 * np.linalg.norm(high - low) + 0.45, 0.75, 1.5), 205 if left else 155, -24)
    font, bar, per_state = ImageFont.load_default(24), 80, round(50 * dt)
    look = distance = None
    with imageio.get_writer(path, fps=50, codec="libx264", quality=8, macro_block_size=8) as out:
        last = (len(states) - 1) * per_state
        for j in range(last + 1):
            k = min(j // per_state, len(states) - 2)
            w = j / per_state - k
            q = (1 - w) * states[k] + w * states[k + 1]
            a, b = states[k, part + 3:part + 7], states[k + 1, part + 3:part + 7]
            turn = (1 - w) * a + w * b * (1 if a @ b >= 0 else -1)
            q[part + 3:part + 7] = turn / np.linalg.norm(turn)
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            hand, p = d.site_xpos[tool].copy(), q[part:part + 3]                # the close-up follows hand and part
            gap = np.linalg.norm(hand - p)
            aim, zoom = (hand + p) / 2 if gap < 0.12 else 0.7 * hand + 0.3 * p, float(np.clip(0.2 + 1.1 * gap, 0.24, 0.5))
            look, distance = (aim, zoom) if look is None else (look + 0.08 * (aim - look), distance + 0.08 * (zoom - distance))
            views = []
            for c in (outside, _camera(look, distance, 230 if left else 130, -18)):
                screen.update_scene(d, c)
                views.append(screen.render())
            frame = Image.fromarray(np.concatenate([np.full((bar, 2 * width, 3), 24, np.uint8), np.concatenate(views, 1)]))
            draw = ImageDraw.Draw(frame)
            draw.text((16, 8), title, font=font, fill=(255, 255, 255))
            draw.text((16, 42), f"{j / 50:4.1f} s" + (f"   {result}" if j == last else ""), font=font, fill=(200, 205, 210))
            out.append_data(np.asarray(frame))
        for _ in range(75):
            out.append_data(np.asarray(frame))
    screen.close()
