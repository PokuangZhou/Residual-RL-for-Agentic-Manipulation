#!/usr/bin/env python3
"""Run a trained policy in simulation.

    python simulate.py --robot r1d --task P12                     live window, right arm
    python simulate.py --robot r1d --task R16 --arm left          left arm
    python simulate.py --robot rebot --task Gm --video gear.mp4   one episode as a video (no display needed)
    python simulate.py --robot rebot --task P8 --episodes 128     success rate over 128 start states
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KIND = {"P": "pegs", "R": "rods", "G": "gears"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=("r1d", "rebot"), default="r1d", help="r1d: Unitree R1D with Dex3-1 hands; rebot: reBot Arm B601-DM")
    ap.add_argument("--task", default="P12", help="P: square peg, R: round rod (size in mm), G: gear. r1d: P8 P12 P16 R8 R12 R16; rebot: P4 P8 P12 P16 R4 R8 R12 R16 Gs Gm Gl")
    ap.add_argument("--arm", choices=("right", "left"), default="right", help="working arm (r1d only)")
    ap.add_argument("--start", type=int, default=0, help="number of the start state, 0-127")
    ap.add_argument("--video", metavar="FILE.mp4", help="save one episode as a video instead of opening a window")
    ap.add_argument("--episodes", type=int, metavar="N", help="run N start states at once without a window and print the success rate")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.video:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import numpy as np
    import torch
    import warp as wp
    wp.config.log_level = wp.LOG_WARNING
    from nist_sim.policy import Policy
    from nist_sim.robots import make_robot
    from nist_sim.simulation import RUNNING, SUCCESS, Simulation

    name = {"r1d": "r1d_dex3", "rebot": "rebot"}[a.robot]
    file = ROOT / f"checkpoints/{name}_{KIND.get(a.task[:1])}.pt"
    checkpoint = torch.load(file, map_location="cpu", weights_only=True) if file.exists() else dict(tasks=[])
    case = f"{a.task}-{a.arm}" if a.robot == "r1d" else a.task
    if case not in checkpoint["tasks"]:
        ap.error(f"{a.robot} has no policy for {a.task} (see --help)")
    robot, settings = make_robot(name, a.arm), checkpoint["settings"]
    starts = np.load(ROOT / f"starts/{name}.npz")[case]
    first = a.start % len(starts)
    n = a.episodes or 1
    title = f"{robot.title}, {a.task}" + (f", {a.arm} arm" if a.robot == "r1d" else "")
    print(f"{title}: loading the simulation (the very first run compiles for 1-2 minutes) ...", flush=True)
    torch.manual_seed(0)
    sim, policy = Simulation(robot, a.task, case, settings, starts, n, a.device), Policy(checkpoint, case, a.device)
    text = ("running", "inserted", "stopped for safety", "time is up")

    def episode(which, each_step=lambda: True):
        """Run until every copy is finished. Returns the outcome and the number of control steps per copy."""
        sim.reset(which)
        result, steps = torch.zeros(n, dtype=torch.long, device=a.device), torch.zeros(n, dtype=torch.long, device=a.device)
        while (result == RUNNING).any() and each_step():
            now = sim.step(policy(sim.observe()))
            steps += result == RUNNING
            result = torch.where(result == RUNNING, now, result)
        return result.cpu().numpy(), steps.cpu().numpy()

    state = lambda: sim.qpos[0].double().cpu().numpy()
    if a.episodes:
        which = (first + np.arange(n)) % len(starts)
        result, _ = episode(which)
        ok = result == SUCCESS
        print(f"inserted: {ok.sum()} of {n} ({100 * ok.mean():.1f} %)   " + "   ".join(f"{text[k]}: {(result == k).sum()}" for k in (2, 3)))
        print("start states that worked:", *np.unique(which[ok]))
    elif a.video:
        from nist_sim.render import video
        states = []
        result, steps = episode([first], lambda: states.append(state()) or True)
        states.append(state())
        print(f"start {first}: {text[result[0]]} after {steps[0] * settings['control_dt']:.1f} s; writing {a.video} ...", flush=True)
        video(a.video, robot, a.task, np.array(states), settings["control_dt"], title, text[result[0]])
    else:
        from nist_sim.render import Window
        window = Window(robot, a.task)
        print("Close the window to stop.")

        def show():
            window.show(state(), settings["control_dt"])
            return window.open
        while window.open:                                                     # one start state after the other
            result, steps = episode([first], show)
            if window.open:
                show()
                print(f"start {first}: {text[result[0]]} after {steps[0] * settings['control_dt']:.1f} s", flush=True)
                window.show(state(), 1.0)
            first = (first + 1) % len(starts)


if __name__ == "__main__":
    main()
