#!/usr/bin/env bash
# Single-process CUB launcher. Run from the repository root on an allocated node.
set -euo pipefail

action=${1:-smoke}
model=${2:-vit}
case "$action" in
    smoke|train|resume|eval|verify) ;;
    *) echo "Usage: bash scripts/cub.sh [smoke|train|resume|eval|verify] [vit|transfg|transfg-fixed|transfg-adaptive|local|paired]" >&2; exit 2 ;;
esac
case "$model" in
    vit|transfg|transfg-fixed|transfg-adaptive|local|paired) ;;
    *) echo "Choose vit, transfg, transfg-fixed, transfg-adaptive, local or paired." >&2; exit 2 ;;
esac
if (( $# > 2 )); then
    echo "For other options, use python -m lrfgvc directly." >&2
    exit 2
fi

root=${DATA_ROOT:-assets/CUB_200_2011}
if [[ -z "${DATA_ROOT:-}" && -d dataset/CUB_200_2011 ]]; then
    root=dataset/CUB_200_2011
fi
weights=${WEIGHTS:-assets/ViT-B_16.npz}
device=${DEVICE:-cuda}
run=${OUT:-runs/cub-28-$model}
config="configs/$model.yaml"
overrides=()
train_settings=()
case "$model" in
    transfg-fixed|transfg-adaptive)
        config=configs/transfg.yaml
        overrides=("part_pool=${model#transfg-}")
        train_settings=(--set "${overrides[@]}")
        ;;
esac
common=(--root "$root" --workers "${WORKERS:-4}" --device "$device")

echo "Model=$model  Data=$root  Output=$run  Device=$device"
if [[ "$action" == train || "$action" == smoke ]] && [[ ! -r "$weights" ]]; then
    echo "Cannot read $weights. Set WEIGHTS to your ViT-B_16.npz path." >&2
    exit 1
fi

if [[ "$device" == cuda* ]]; then
    python - "$device" <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    sys.exit("CUDA unavailable. Check GPU allocation and your PyTorch build.")
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, torch.cuda.get_device_name(sys.argv[1]))
PY
fi

case "$action" in
    smoke)
        python -m lrfgvc check --root "$root" --config "$config" "${train_settings[@]}"
        mkdir -p "$run"
        smoke_dir=$(mktemp -d "$run/smoke-XXXXXX")
        echo "Writing smoke results to $smoke_dir"
        python -u -m lrfgvc smoke "${common[@]}" --weights "$weights" \
            --config "$config" --out "$smoke_dir" --set batch=2 accum=1 "${overrides[@]}"
        ;;
    train)
        python -u -m lrfgvc train "${common[@]}" --weights "$weights" \
            --config "$config" --out "$run/train" "${train_settings[@]}"
        ;;
    resume)
        python -u -m lrfgvc train "${common[@]}" --out "$run/train" --resume
        ;;
    eval)
        python -u -m lrfgvc eval "${common[@]}" --split val \
            --checkpoint "$run/train/best.pt" --out "$run/val"
        ;;
    verify)
        for file in "$run/train/best.pt" "$run/val/evaluation.json" "$run/val/predictions.npz"; do
            if [[ ! -r "$file" ]]; then
                echo "Missing baseline file: $file" >&2
                exit 1
            fi
        done
        out=$(mktemp -d "$run/val-source-XXXXXX")
        echo "Writing verification to $out"
        extra=()
        if [[ "$model" == transfg* ]]; then
            extra+=(--save-parts)
        fi
        python -u -m lrfgvc eval "${common[@]}" --split val \
            --checkpoint "$run/train/best.pt" --out "$out" "${extra[@]}"
        python -m tools.verify_predictions "$run/val" "$out"
        ;;
esac
