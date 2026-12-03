#!/bin/bash

#SBATCH --job-name=skv-gamma-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --array=0
#SBATCH --output=skv-gamma-cpu-%A_%a.log
#SBATCH --error=skv-gamma-cpu-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root.}"

# Magnum checks CUDA during import, before the simulation parses --device.
export CUDA_DEVICE=-1 CUDA_VISIBLE_DEVICES=""

# Run the same launcher as Bash, using this file's Slurm resource requests.
# By default, initialize and save the first frame without integrating.
exec bash 08-SkV-pair/_scripts/gamma-sweep.sh cpu "${1:-0}" "${@:2}"
