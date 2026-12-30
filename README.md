# Residual RL for Agentic Manipulation

Trained reinforcement-learning policies that pick up a part and insert it into the NIST assembly board, ready to run in simulation:

| Robot | `--robot` | Square pegs | Round rods | Gears |
|---|---|---|---|---|
| Unitree R1D with Dex3-1 hands (right or left arm) | `r1d` | `P8` `P12` `P16` | `R8` `R12` `R16` | – |
| reBot Arm B601-DM | `rebot` | `P4` `P8` `P12` `P16` | `R4` `R8` `R12` `R16` | `Gs` `Gm` `Gl` |

The numbers are the part sizes in mm; `Gs`, `Gm` and `Gl` are the small, medium and large gear.

## Set up the environment

You need Linux, `git`, about 6 GB of disk space and an NVIDIA GPU with driver 580 or newer (check with `nvidia-smi`).

```bash
git clone https://github.com/PokuangZhou/Residual-RL-for-Agentic-Manipulation.git
cd Residual-RL-for-Agentic-Manipulation
bash setup.sh
source .venv/bin/activate
```

`setup.sh` installs Python 3.12 and the packages into `.venv`, and downloads the board and the reBot model into `thirdparty/`.

## Run the simulation

The checkpoint in `checkpoints/` is chosen from the robot and the task. The very first run takes one to two minutes longer, because the simulator is compiled for your GPU.

**Watch it live** (one start position after the other, until you close the window):

```bash
python simulate.py --robot r1d --task P12               # Unitree R1D, 12 mm peg, right arm
python simulate.py --robot r1d --task R16 --arm left    # 16 mm rod, left arm
python simulate.py --robot rebot --task Gm              # reBot, medium gear
```

**Save a video** (works without a display):

```bash
python simulate.py --robot r1d --task R12 --video rod.mp4
```

**Measure the success rate** over the 128 start positions of a task. It also lists the starts that worked:

```bash
python simulate.py --robot rebot --task P8 --episodes 128
```

Add `--start N` (0–127) to choose the start position. Runs on the GPU are not exactly repeatable, so a start can succeed once and fail another time.
