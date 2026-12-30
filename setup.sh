#!/bin/bash
# Sets everything up inside this folder:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

# 1. the NVIDIA driver must support CUDA 13
cuda=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*" | awk '{print $3}' || true)
if [ -z "$cuda" ] || [ "${cuda%%.*}" -lt 13 ]; then
  echo "An NVIDIA GPU with driver 580 or newer (CUDA 13) is needed; found CUDA '${cuda:-none}'." >&2
  exit 1
fi

# 2. third-party files, at fixed versions: the NIST board scenes and the reBot arm model
fetch() {  # folder, address, version, needed files...
  if [ ! -d "$1/.git" ]; then
    git clone --quiet --filter=blob:none --no-checkout "$2" "$1"
    git -C "$1" sparse-checkout set --no-cone "${@:4}"
  fi
  git -C "$1" checkout --quiet "$3"
}
fetch thirdparty/assembly-nist https://github.com/suniique/assembly-nist.git eb5d15e004591d380c0d521da67e025ebee37703 \
  /pyproject.toml /README.md /LICENSE /assembly_policy/ /assets/meshes/ /assets/hulls/ /assets/franka/panda.xml
fetch thirdparty/reBot-DevArm https://github.com/Seeed-Projects/reBot-DevArm.git c6926970a342bc32d2efc1614d33451e0ceb7b1b \
  '/LICENSE*' /Rebot_Arm_description/DM/

# 3. Python 3.12 environment in .venv
if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps -e thirdparty/assembly-nist

.venv/bin/python -c "import torch, mujoco_warp, assembly_policy; print('GPU:', torch.cuda.get_device_name(0))"
echo "Setup finished. Next:  source .venv/bin/activate"
