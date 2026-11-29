#!/bin/bash
# submit_baseline.sh — STRIDE: pretrained EdgeTAM on all probing clips + swap summary
#SBATCH --job-name=stride_base
#SBATCH --output=logs/base_%j.log
#SBATCH --error=logs/base_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=1:59:00
#SBATCH --partition=gpu-preempt-highvram
#SBATCH --constraint=a100|l40s

module load cuda/12.6
eval "$(conda shell.bash hook)"
conda activate /home/ppsridhar_umass_edu/stride/env
export HF_HOME=/home/ppsridhar_umass_edu/stride/cache

cd /home/ppsridhar_umass_edu/stride
nvidia-smi

# clips.txt: one line per clip -> <video filename in data/clips/> <x> <y>
while read -r CLIP X Y; do
    [[ -z "$CLIP" || "$CLIP" == \#* ]] && continue
    NAME="${CLIP%.*}"
    echo "=== $NAME ($X, $Y) ==="
    python extract_frames.py "data/clips/$CLIP" "data/frames/$NAME" 2000
    python run_edgetam.py "data/frames/$NAME" "$X" "$Y" "results/${NAME}_overlay.mp4"
done < <(sed 's/\r$//' clips.txt)

# per-clip lost % and candidate swap frames -> results/baseline_summary.csv
python flag_swaps.py results

echo "done"