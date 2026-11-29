module load conda/latest 2>/dev/null || module load conda
module load cuda/12.6
export CONDA_PKGS_DIRS="/home/ppsridhar_umass_edu/stride/.env/conda_pkgs"
conda activate "/home/ppsridhar_umass_edu/stride/env"
