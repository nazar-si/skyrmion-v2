#!/bin/bash

#SBATCH --job-name=skv-gamma
#SBATCH --partition=gpu
#SBATCH --nodelist=parma29
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=1-25:2%1
#SBATCH --output=skv-gamma-%A_%a.log
#SBATCH --error=skv-gamma-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root.}"
if [[ ! -f 08-SkV-pair.py ]]; then
    printf 'Submit from the repository root containing 08-SkV-pair.py.\n' >&2
    exit 1
fi

python_bin=${SKV_PYTHON:-.venv/bin/python}
if [[ ! -x "$python_bin" ]]; then
    printf 'Python executable missing at %s. Set SKV_PYTHON to the Python executable in the CUDA environment.\n' "$python_bin" >&2
    exit 1
fi

printf -v gamma '0.%02d' "${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm job array.}"
printf 'Job %s on %s, gamma=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$gamma"

# Run CUDA in eager mode on nodes where Triton cannot find Python.h.
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export TORCH_DISABLE_NATIVE_JIT="${TORCH_DISABLE_NATIVE_JIT:-1}"

# Use 04-creation.py's reduced geometry, DMI and damping with the SI scales
# from 08-SkV-pair.py. The positions start 0.20 domain-wall lengths apart.
exec "$python_bin" -u 08-SkV-pair.py \
    --name "d0p20-only-vortex-gamma-${gamma/./p}" \
    --device cuda \
    --half-width 5 --half-height 5 --cell-size 0.025 \
    --ms 1e5 --exchange 1e-11 --anisotropy 1e3 \
    --epsilon 0.3 --damping 0.05 \
    --skyrmion-position -0.10 0 --vortex-position 0.10 0 \
    --beta 0 --gamma "$gamma" \
    --radius 0.7 --delta 0.7 \
    --steps 10000 --stride 10
