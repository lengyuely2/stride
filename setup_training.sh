#!/bin/bash
# setup_training.sh — one-time setup for distillation (login or compute node):
#   cd ~/stride && bash setup_training.sh
# Installs the SAM 2 training code, its packages, the teacher checkpoint, the training config,
# and the multi-object fix to the EdgeTAM repo (see patch_edgetam.py).
set -e
ROOT=/home/ppsridhar_umass_edu/stride
cd $ROOT
PY=$ROOT/env/bin/python
[ -x "$PY" ] || { echo "env not found at $ROOT/env"; exit 1; }

# 1. SAM 2 training code (works with EdgeTAM's model code, which is installed as the sam2 package)
if [ ! -d training ]; then
    git clone -q --depth 1 https://github.com/facebookresearch/sam2.git sam2_src
    cp -r sam2_src/training .
    rm -rf sam2_src
fi
$PY -m pip install -q "fvcore>=0.1.5.post20221221" "tensorboard>=2.17.0" "submitit>=1.5.1" \
    "pandas>=2.2.2" "scikit-image>=0.24.0" "tensordict>=0.6.0" "pycocotools>=2.0.8"

# 2. EdgeTAM fix: multi-object perceiver crash
$PY patch_edgetam.py EdgeTAM

# 3. training config, placed where the training code looks for configs
mkdir -p EdgeTAM/sam2/configs/distill
cp edgetam_distill.yaml EdgeTAM/sam2/configs/distill/

# 4. teacher checkpoint (SAM 2.1 Hiera-L, ~900 MB)
CK=EdgeTAM/checkpoints/sam2.1_hiera_large.pt
[ -f $CK ] || wget -q -O $CK https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

mkdir -p logs
echo "setup done"
