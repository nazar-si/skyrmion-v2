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

# Each array task runs up to three consecutive gamma values on one GPU.
group=${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm job array.}
if (( group > 4 )); then
    printf 'Select array indices from 0 to 4.\n' >&2
    exit 2
fi

gammas=()
first_gamma=$((1 + 6 * group))
for ((hundredths = first_gamma; hundredths < first_gamma + 6 && hundredths <= 25; hundredths += 2)); do
    printf -v gamma '0.%02d' "$hundredths"
    gammas+=("$gamma")
done

log_prefix="skv-gamma-${SLURM_ARRAY_JOB_ID}_${group}"
printf 'Job %s on %s, gamma values: %s\n' "$SLURM_JOB_ID" "$(hostname)" "${gammas[*]}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export TORCH_DISABLE_NATIVE_JIT="${TORCH_DISABLE_NATIVE_JIT:-1}"

exec srun --ntasks="${#gammas[@]}" --cpus-per-task=1 --cpu-bind=verbose,cores \
    --kill-on-bad-exit=0 --output="${log_prefix}-%t.log" --error="${log_prefix}-%t.err" \
    bash -euo pipefail -c '
        python_bin=$1
        shift
        gammas=("$@")
        gamma=${gammas[SLURM_LOCALID]}
        printf "Worker %s, gamma=%s, CUDA_VISIBLE_DEVICES=%s\n" \
            "$SLURM_LOCALID" "$gamma" "${CUDA_VISIBLE_DEVICES:-unset}"

        # Use the reduced settings from 04-creation.py and the SI material scales
        # from 08-SkV-pair.py. The initial separation is 0.20 domain-wall lengths.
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
    ' gamma-worker "$python_bin" "${gammas[@]}"
