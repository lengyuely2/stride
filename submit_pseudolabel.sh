#!/bin/bash
# submit_pseudolabel.sh — distillation step 1: SAM 2.1-L (teacher) labels every clip in clips.txt
#   sbatch submit_pseudolabel.sh
# Output: data/distill/ (frames, labels, train/val lists, preview videos, summary.csv)
#SBATCH --job-name=stride_plabel
#SBATCH --output=logs/plabel_%j.log
#SBATCH --error=logs/plabel_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=3:59:00
#SBATCH --partition=gpu-preempt-highvram
#SBATCH --constraint=a100
#SBATCH --qos=short

module load cuda/12.6
ROOT=/home/ppsridhar_umass_edu/stride
PY=$ROOT/env/bin/python
export HF_HOME=$ROOT/cache
cd $ROOT
nvidia-smi

# frames for every clip (15 fps, 720p, whole video)
mkdir -p data/frames
while read -r CLIP REST || [ -n "$CLIP" ]; do   # also reads a last line without newline
    [[ -z "$CLIP" || "$CLIP" == \#* ]] && continue
    NAME="${CLIP%.*}"
    if [ ! -f "data/frames/$NAME/.done" ]; then
        $PY extract_frames.py "data/clips/$CLIP" "data/frames/$NAME" 100000 && touch "data/frames/$NAME/.done"
    fi
done < <(sed 's/\r$//; s/#.*//' clips.txt)

# REDO=1 sbatch submit_pseudolabel.sh  -> label every clip again (e.g. after a label-rule change)
$PY make_pseudo_labels.py clips.txt --teacher sam2.1_large ${REDO:+--redo}
cat data/distill/summary.csv