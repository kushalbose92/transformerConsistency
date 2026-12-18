#!/bin/bash
# Slurm array wrapper (Triton): one array task = one (dataset, n, mode, seed) combination.
#   LIST=1 bash run_graph.sh                     # shows the count N of combinations
#   sbatch --array=0-<N-1> job_array.sh run_graph.sh
#   sbatch --array=0-<N-1> --export=ALL,DATASETS=ZINC,SEEDS=0 job_array.sh run_graph.sh
# (the same environment variables as for run_*.sh must be passed when listing and submitting)
#SBATCH --job-name=tc
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err

source /scratch/work/bosek1/gnn/bin/activate
echo "node $(hostname) | task ${SLURM_ARRAY_TASK_ID} | $1"
nvidia-smi -L
TASK_ID=${SLURM_ARRAY_TASK_ID} bash "$1"
