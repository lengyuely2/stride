#!/bin/bash
# submit_variants_seq.sh — run several tracker variants one after another in ONE job
# (use when the per-user job limit blocks the array version, submit_compare.sh).
#
#   sbatch submit_variants_seq.sh                                  # the joint-tracking variants
#   sbatch submit_variants_seq.sh edgetam_joint_correct            # just one
#   sbatch submit_variants_seq.sh edgetam edgetam_motion sam2.1_large edgetam_joint_correct
#   CLIPS=data/distill/clips_val.txt sbatch submit_variants_seq.sh edgetam edgetam_distilled sam2.1_large
#
# clips.txt:  <clip> <x> <y> [<dx> <dy>]   (dx dy = distractor click; if missing, *_joint* variants
#             find the look-alike automatically in frame 0)
#
# Highlight the distractor (blue) in the overlay videos too:
#   SHOW_DISTRACTOR=1 sbatch submit_variants_seq.sh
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
#SBATCH --constraint=a100

module load cuda/12.6
PY=/home/ppsridhar_umass_edu/stride/env/bin/python
export HF_HOME=/home/ppsridhar_umass_edu/stride/cache

ROOT=/home/ppsridhar_umass_edu/stride
cd $ROOT
nvidia-smi

declare -A FLAGS=(
    [edgetam]="--model edgetam"
    [edgetam_motion_sel]="--model edgetam --motion --no-reprompt"
    [edgetam_motion]="--model edgetam --motion"
    [sam2.1_large]="--model sam2.1_large"
    [edgetam_joint]="--model edgetam --no-assign"
    [edgetam_joint_assign]="--model edgetam --no-correct"
    [edgetam_joint_correct]="--model edgetam"
    [edgetam_distilled]="--model edgetam --ckpt $ROOT/distill_logs/edgetam_mask_kd/checkpoints/checkpoint.pt"
)
CLIPS=${CLIPS:-clips.txt}   # e.g. CLIPS=data/distill/clips_val.txt for the held-out clips
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(edgetam_joint edgetam_joint_assign edgetam_joint_correct)

for V in "${VARIANTS[@]}"; do
    F=${FLAGS[$V]}
    if [ -z "$F" ]; then echo "unknown variant: $V"; continue; fi
    echo "################ variant: $V ($F)"

    CK=EdgeTAM/checkpoints/sam2.1_hiera_large.pt
    if [[ "$V" == sam2.1_large && ! -f $CK ]]; then
        wget -q -O $CK https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
    fi

    mkdir -p results/$V data/frames
    while read -r CLIP X Y DX DY || [ -n "$CLIP" ]; do
        [[ -z "$CLIP" || "$CLIP" == \#* ]] && continue
        NAME="${CLIP%.*}"
        EXTRA=""
        if [[ "$V" == *_joint* ]]; then
            if [[ "$DX" == "-" ]]; then
                echo "skip $NAME: no look-alike visible in frame 0"; continue
            elif [[ -z "$DX" || -z "$DY" || "$DX" == \#* || "$DY" == \#* ]]; then
                EXTRA="--auto-distractor"      # no click given: find the look-alike automatically
            else
                EXTRA="--distractor $DX $DY"
            fi
        fi
        [[ "$V" == *_joint* && "${SHOW_DISTRACTOR:-0}" == 1 ]] && EXTRA="$EXTRA --show-distractor"
        echo "=== $V / $NAME ($X, $Y) $EXTRA ==="
        if [ ! -f "data/frames/$NAME/.done" ]; then
            $PY extract_frames.py "data/clips/$CLIP" "data/frames/$NAME" 2000 && touch "data/frames/$NAME/.done"
        fi
        $PY run_tracker.py "data/frames/$NAME" "$X" "$Y" "results/$V/${NAME}_overlay.mp4" $F $EXTRA
    done < <(sed 's/\r$//; s/#.*//' "$CLIPS")

    $PY flag_swaps.py results/$V
done

$PY compare_variants.py results
echo "done"