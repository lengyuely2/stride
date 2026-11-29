#!/bin/bash
# submit_davis.sh — STRIDE: DAVIS 2017 val J&F for pretrained EdgeTAM
# Downloads DAVIS and the evaluator on first run, then predicts and scores.
# Expected: J&F close to 87.7 (EdgeTAM paper).
#SBATCH --job-name=stride_davis
#SBATCH --output=logs/davis_%j.log
#SBATCH --error=logs/davis_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=1:59:00
#SBATCH --partition=gpu-preempt
#SBATCH --constraint=a100

set -e
module load cuda/12.6
eval "$(conda shell.bash hook)"
conda activate /home/ppsridhar_umass_edu/stride/env
export HF_HOME=/home/ppsridhar_umass_edu/stride/cache

ROOT=/home/ppsridhar_umass_edu/stride
cd $ROOT
nvidia-smi

# ---- one-time setup ---------------------------------------------------------
if [ ! -d data/DAVIS ]; then
    mkdir -p data && cd data
    wget -q https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
    unzip -q DAVIS-2017-trainval-480p.zip && rm DAVIS-2017-trainval-480p.zip
    cd $ROOT
fi
if [ ! -d davis2017-evaluation ]; then
    git clone -q https://github.com/davisvideochallenge/davis2017-evaluation.git
    pip install -q scikit-image pandas opencv-python
fi

# ---- predict ----------------------------------------------------------------
OUT=$ROOT/results/davis_edgetam
cd $ROOT/EdgeTAM
python tools/vos_inference.py \
    --sam2_cfg configs/edgetam.yaml \
    --sam2_checkpoint ./checkpoints/edgetam.pt \
    --base_video_dir $ROOT/data/DAVIS/JPEGImages/480p \
    --input_mask_dir $ROOT/data/DAVIS/Annotations/480p \
    --video_list_file $ROOT/data/DAVIS/ImageSets/2017/val.txt \
    --output_mask_dir $OUT

# ---- score ------------------------------------------------------------------
cd $ROOT/davis2017-evaluation
python evaluation_method.py --task semi-supervised \
    --davis_path $ROOT/data/DAVIS --results_path $OUT

echo "J&F results: $OUT/global_results-val.csv"
cat $OUT/global_results-val.csv