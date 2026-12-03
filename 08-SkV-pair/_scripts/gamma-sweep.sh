#!/bin/bash

#SBATCH --job-name=skv-gamma
#SBATCH --partition=gpu
#SBATCH --nodelist=parma29
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-4%4
#SBATCH --output=skv-gamma-%A_%a.log
#SBATCH --error=skv-gamma-%A_%a.err

set -euo pipefail

device=${1:-cuda}
steps=${2:-10000}

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root.}"
if [[ ! -f 08-SkV-pair.py ]]; then
    printf 'Submit from the repository root containing 08-SkV-pair.py.\n' >&2
    exit 1
fi

python_bin=${SKV_PYTHON:-"$HOME/skyrmions/notebooks/.venv/bin/python"}
if [[ ! -x "$python_bin" ]]; then
    printf 'Python executable missing at %s. Set SKV_PYTHON to the Python executable in your simulation environment.\n' "$python_bin" >&2
    exit 1
fi

# The Python submitter supplies an ordered list after the device and step count.
if (( $# > 2 )); then
    sweep_gammas=("${@:3}")
else
    sweep_gammas=(0.01 0.03 0.05 0.07 0.09 0.11 0.13 0.15 0.17 0.19 0.21 0.23 0.25)
fi

group=${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm job array.}
first_index=$((3 * group))
if (( first_index >= ${#sweep_gammas[@]} )); then
    printf 'Array group %s has no gamma values. Valid group indices: 0 through %s.\n' \
        "$group" "$(( (${#sweep_gammas[@]} - 1) / 3 ))" >&2
    exit 2
fi
gammas=("${sweep_gammas[@]:first_index:3}")

name_prefix=d0p20-only-vortex
log_name=skv-gamma
if [[ "$device" == cpu ]]; then
    name_prefix=cpu-test-d0p20-only-vortex
    log_name=skv-gamma-cpu
fi
log_prefix="${log_name}-${SLURM_ARRAY_JOB_ID}_${group}"
printf 'Job %s on %s, gamma values: %s\n' "$SLURM_JOB_ID" "$(hostname)" "${gammas[*]}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export TORCH_DISABLE_NATIVE_JIT="${TORCH_DISABLE_NATIVE_JIT:-1}"

exec srun --ntasks="${#gammas[@]}" --cpus-per-task=1 --cpu-bind=verbose,cores \
    --kill-on-bad-exit=0 --output="${log_prefix}-%t.log" --error="${log_prefix}-%t.err" \
    bash -euo pipefail -c '
        python_bin=$1
        device=$2
        steps=$3
        name_prefix=$4
        shift 4
        gammas=("$@")
        gamma=${gammas[SLURM_LOCALID]}
        printf "Worker %s, gamma=%s, device=%s, CUDA_VISIBLE_DEVICES=%s\n" \
            "$SLURM_LOCALID" "$gamma" "$device" "${CUDA_VISIBLE_DEVICES:-unset}"

        # Use the reduced settings from 04-creation.py and the SI material scales
        # from 08-SkV-pair.py. The initial separation is 0.20 domain-wall lengths.
        exec "$python_bin" -u 08-SkV-pair.py \
            --name "${name_prefix}-gamma-${gamma/./p}" \
            --device "$device" \
            --half-width 5 --half-height 5 --cell-size 0.025 \
            --ms 1e5 --exchange 1e-11 --anisotropy 1e3 \
            --epsilon 0.45 --damping 0.05 \
            --skyrmion-position -0.10 0 --vortex-position 0.10 0 \
            --beta 0 --gamma "$gamma" \
            --radius 0.7 --delta 0.7 \
            --steps "$steps" --stride 10
    ' gamma-worker "$python_bin" "$device" "$steps" "$name_prefix" "${gammas[@]}"
