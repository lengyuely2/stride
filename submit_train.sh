#!/bin/bash
# submit_train.sh — distillation step 2: fine-tune EdgeTAM on the teacher's labels
#   sbatch submit_train.sh
# The job stops at the 2-hour limit; submit it again and it resumes from the last checkpoint
# (distill_logs/edgetam_mask_kd/checkpoints/checkpoint.pt) until all epochs are done.
# Loss curves: tensorboard --logdir distill_logs/edgetam_mask_kd/tensorboard
#SBATCH --job-name=stride_train
#SBATCH --output=logs/train_%j.log
#SBATCH --error=logs/train_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=3:59:00
#SBATCH --partition=gpu-preempt-highvram
#SBATCH --constraint=a100
#SBATCH --qos=short

module load cuda/12.6
ROOT=/home/ppsridhar_umass_edu/stride
PY=$ROOT/env/bin/python
export HF_HOME=$ROOT/cache
export STRIDE_ROOT=$ROOT
export PYTHONPATH=$ROOT:$PYTHONPATH
cd $ROOT
nvidia-smi

[ -s data/distill/train_list.txt ] || { echo "no training labels: run submit_pseudolabel.sh first"; exit 1; }
# label check: drop clips whose teacher labels look wrong (only on the first submission)
if [ ! -f data/distill/exclude_list.txt ]; then
    $PY check_labels.py data/distill
fi
cp edgetam_distill.yaml EdgeTAM/sam2/configs/distill/
$PY training/train.py -c configs/distill/edgetam_distill.yaml --use-cluster 0 --num-gpus 1