#!/bin/bash
# Slurm job for the sample-size sweep of one modality (its datasets run sequentially).
#   sbatch --job-name=ss_graph    sample_size_job.sh graph
#   sbatch --job-name=ss_vision   sample_size_job.sh vision
#   sbatch --job-name=ss_language sample_size_job.sh language
# Resubmitting the same command continues where the previous job stopped (finished runs are skipped).
#SBATCH --time=5-00:00:00
#SBATCH --partition=gpu-a100-80g,gpu-h100-80g,gpu-v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gpus=1
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err

set -u
MODALITY=${1:?usage: sbatch sample_size_job.sh <graph|vision|language> [extra sweep args]}
shift
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source /scratch/work/bosek1/gnn/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-6}
echo "node $(hostname) | job ${SLURM_JOB_ID:-local} | modality $MODALITY | $(date '+%F %T')"
nvidia-smi -L
python sample_size_sweep.py --modality "$MODALITY" "$@"
