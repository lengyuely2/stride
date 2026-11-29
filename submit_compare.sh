#!/bin/bash
# submit_variants_seq.sh — run several tracker variants one after another in ONE job
# (use when the per-user job limit blocks the array version, submit_compare.sh).
#
#   sbatch submit_variants_seq.sh                                  # the 3 missing variants
#   sbatch submit_variants_seq.sh edgetam_motion                   # just one
#   sbatch submit_variants_seq.sh edgetam edgetam_motion_sel edgetam_motion sam2.1_large
#
# When it finishes:  python compare_variants.py results
#SBATCH --job-name=stride_seq
#SBATCH --output=logs/seq_%j.log
#SBATCH --error=logs/seq_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=1:59:00
#SBATCH --partition=gpu-preempt-highvram
#SBATCH --constraint="a100|l40s"

module load cuda/12.6
eval "$(conda shell.bash hook)"
conda activate /home/ppsridhar_umass_edu/stride/env
export HF_HOME=/home/ppsridhar_umass_edu/stride/cache

ROOT=/home/ppsridhar_umass_edu/stride
cd $ROOT
nvidia-smi

declare -A FLAGS=(
    [edgetam]="--model edgetam"
    [edgetam_motion_sel]="--model edgetam --motion --no-reprompt"
    [edgetam_motion]="--model edgetam --motion"
    [sam2.1_large]="--model sam2.1_large"
)
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(edgetam_motion_sel edgetam_motion sam2.1_large)

for V in "${VARIANTS[@]}"; do
    F=${FLAGS[$V]}
    if [ -z "$F" ]; then echo "unknown variant: $V"; continue; fi
    echo "################ variant: $V ($F)"

    CK=EdgeTAM/checkpoints/sam2.1_hiera_large.pt
    if [[ "$V" == sam2.1_large && ! -f $CK ]]; then
        wget -q -O $CK https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
    fi

    mkdir -p results/$V data/frames
    while read -r CLIP X Y; do
        [[ -z "$CLIP" || "$CLIP" == \#* ]] && continue
        NAME="${CLIP%.*}"
        echo "=== $V / $NAME ($X, $Y) ==="
        if [ ! -f "data/frames/$NAME/.done" ]; then
            python extract_frames.py "data/clips/$CLIP" "data/frames/$NAME" 2000 && touch "data/frames/$NAME/.done"
        fi
        python run_tracker.py "data/frames/$NAME" "$X" "$Y" "results/$V/${NAME}_overlay.mp4" $F
    done < <(sed 's/\r$//' clips.txt)

    python flag_swaps.py results/$V
done

python compare_variants.py results
echo "done"