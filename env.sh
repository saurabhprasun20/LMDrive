#!/usr/bin/env bash
set -euo pipefail

# ==== EDIT THESE IF NEEDED =====================================================
ENV_NAME="lmdrive-cu12"                       # new conda env
PYVER="3.10"                                  # Python for RTX 5080-compatible Torch
LMDRIVE_ROOT="$HOME/Downloads/workspace/LMDrive"
HOST_SRC="$HOME/build/carla"                  # CARLA 0.9.10.1 source tree (you already have this)
CARLA_ROOT="$HOME/software/carla_0.9.10.1/"   # your chosen runtime CARLA folder (symlink or real)
# Pick a Torch CUDA-12.x build that supports SM 12.0 (RTX 50-series).
# 2.5.1+cu126 is common; adjust if pytorch.org suggests a different index.
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu126"
TORCH_PKGS="torch torchvision torchaudio"     # will install latest for that CUDA line
TORCH_VERSION_TAG="2.5.1"                     # used only for torch-scatter link below
PYG_CUDA_TAG="cu126"                          # try cu126 first; see note below
# ==============================================================================

echo "==> 1) Create env ${ENV_NAME} (Python ${PYVER})"
conda create -y -n "${ENV_NAME}" "python=${PYVER}"
# shellcheck source=/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
python -m pip install -U pip

echo "==> 2) Install CUDA-12.x PyTorch (supports SM 12.0)"
pip install ${TORCH_PKGS} --index-url "${TORCH_INDEX_URL}"

echo "==> 3) Install torch-scatter matching your Torch/CUDA"
# Try the exact CUDA page; if it 404s, fall back to cu124 (often available).
if ! pip install torch-scatter -f "https://data.pyg.org/whl/torch-${TORCH_VERSION_TAG}+${PYG_CUDA_TAG}.html"; then
  echo "torch-scatter for ${PYG_CUDA_TAG} not found; trying cu124 page..."
  pip install torch-scatter -f "https://data.pyg.org/whl/torch-${TORCH_VERSION_TAG}+cu124.html"
fi

echo "==> 4) Core pins that worked for your LAVIS/LMDrive stack"
pip install "opencv-python-headless==4.5.5.64" "numpy<2" \
            "huggingface_hub==0.25.2" "diffusers==0.16.0" \
            "transformers==4.33.1" "tokenizers<0.15" \
            "spacy==3.7.5" "packaging<26"

echo "==> 5) Build CARLA 0.9.10.1 PythonAPI egg for Python ${PYVER}"
# We compile inside an 18.04 container (same as before), but target Py 3.10.
# This only touches the HOST_SRC tree; outputs to HOST_SRC/PythonAPI/carla/dist/
PY_DOT="${PYVER}"            # e.g., 3.10
PY_TAG="py3.${PY_DOT##*.}"   # e.g., py3.10

docker run --rm -it -u "$(id -u)":"$(id -g)" -v "${HOST_SRC}":/carla ubuntu:18.04 bash -lc '
set -eux
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y software-properties-common gnupg apt-transport-https wget curl lsb-release
add-apt-repository -y ppa:deadsnakes/ppa
wget -O - https://apt.llvm.org/llvm-snapshot.gpg.key | apt-key add -
echo "deb http://apt.llvm.org/bionic/ llvm-toolchain-bionic-8 main" > /etc/apt/sources.list.d/llvm8.list
apt-get update
apt-get install -y build-essential clang-8 lld-8 g++-7 cmake ninja-build libvulkan1 \
                   python3.10 python3.10-dev python3.10-distutils python3-pip git \
                   libpng-dev libtiff5-dev libjpeg-dev tzdata sed unzip autoconf libtool rsync libxml2-dev
update-alternatives --install /usr/bin/clang clang /usr/bin/clang-8 180
update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-8 180
python3.10 -m pip install -Iv setuptools==47.3.1 wheel==0.45.1 distro
git config --global --add safe.directory /carla
cd /carla
# Pre-seed third-parties to avoid dead links (no-op if Build already has them)
mkdir -p Build
[ -f Build/boost_1_72_0.tar.gz ] || curl -L -o Build/boost_1_72_0.tar.gz https://archives.boost.io/release/1.72.0/source/boost_1_72_0.tar.gz
[ -f Build/xerces-c-3.2.3.tar.gz ] || curl -L -o Build/xerces-c-3.2.3.tar.gz https://archive.apache.org/dist/xerces/c/3/sources/xerces-c-3.2.3.tar.gz
# If libs are already installed, this will be a quick no-op; otherwise it will build them.
make setup || true
# Build the Python API for Py 3.10
make PythonAPI ARGS="--python-version=3.10"
ls -l PythonAPI/carla/dist/
'

EGG_PATH="${HOST_SRC}/PythonAPI/carla/dist/carla-0.9.10-${PY_TAG}-linux-x86_64.egg"
if [ ! -f "${EGG_PATH}" ]; then
  echo "ERROR: Expected egg not found at ${EGG_PATH}"
  exit 1
fi
echo "==> Built egg: ${EGG_PATH}"

echo "==> 6) Make the egg visible to this env (drop a .pth pointing at the egg)"
SITE_PKGS=$(python - <<'PY'
import site, sys
c=[p for p in site.getsitepackages() if "site-packages" in p]
print(c[0] if c else site.getusersitepackages())
PY
)
echo "${EGG_PATH}" > "${SITE_PKGS}/carla_0910_egg.pth"

echo "==> 7) LMDrive subpackages (+ leaderboard/scenario deps) in this env"
pip install -e "${LMDRIVE_ROOT}/vision_encoder"
pip install -e "${LMDRIVE_ROOT}/LAVIS"
pip install py-trees==0.8.3 pygame==2.1.0 ephem==3.7.7.1 dictor==0.1.12 xmlschema==1.10.0

echo "==> 8) Quick CUDA & CARLA sanity checks"
python - <<'PY'
import torch, carla
print("Torch:", torch.__version__, "| CUDA:", torch.version.cuda, "| GPU avail:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn(2,3, device="cuda") if torch.cuda.is_available() else torch.randn(2,3)
y = torch.randn(3,2, device=x.device)
z = x @ y
print("Matmul device:", z.device)
print("CARLA client present:", hasattr(carla, "Client"))
PY

echo "==> 9) Write / refresh env.lmdrive.sh to point at this CARLA and add PYTHONPATH"
cat > "${LMDRIVE_ROOT}/env.lmdrive.sh" <<EOF
# LMDrive/env.lmdrive.sh
export CARLA_ROOT="${CARLA_ROOT}"
export LEADERBOARD_ROOT="${LMDRIVE_ROOT}/leaderboard"
export SCENARIO_RUNNER_ROOT="${LMDRIVE_ROOT}/scenario_runner"
egg=\$(ls "\$CARLA_ROOT"/PythonAPI/carla/dist/carla-*-py3.*-linux-x86_64.egg 2>/dev/null | head -n 1 || true)
export PYTHONPATH="\$CARLA_ROOT/PythonAPI/carla/:\$SCENARIO_RUNNER_ROOT:\$LEADERBOARD_ROOT\${egg:+:\$egg}:\$PYTHONPATH"
echo "[LMDrive] CARLA_ROOT=\$CARLA_ROOT"
echo "[LMDrive] LB=\$LEADERBOARD_ROOT  SR=\$SCENARIO_RUNNER_ROOT"
EOF

echo
echo "All set. Next steps (every new shell):"
echo "  conda activate ${ENV_NAME}"
echo "  source ${LMDRIVE_ROOT}/env.lmdrive.sh"
echo
echo "Then run the tiny eval:"
cat <<'EOF'
TEAM_AGENT=leaderboard/team_code/lmdriver_agent.py \
TEAM_CONFIG=leaderboard/team_code/lmdrive_config.py \
CHECKPOINT_ENDPOINT=results/lmdrive_result.json \
SCENARIOS=leaderboard/data/LangAuto/tiny.json \
ROUTES=leaderboard/data/LangAuto/tiny.xml \
CUDA_VISIBLE_DEVICES=0 \
./leaderboard/scripts/run_evaluation.sh
EOF
