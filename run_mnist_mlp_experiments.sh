#!/usr/bin/env bash
# [MOD] Run the MNIST10 classical MLP comparison at two widths and all current VQC attack bounds.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
TASK="${TASK:-mnist10}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "Error: no Python interpreter found. Install python3 or set PYTHON_BIN." >&2
    exit 1
  fi
fi

WIDTHS=(10 4)
# [MOD] Run one seed now; add values here to train and evaluate independent MLP checkpoints.
SEEDS=(1)
EPSILONS=(0.1 0.2 0.3 0.5)

for width in "${WIDTHS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "Training MNIST MLP width=${width}, seed=${seed}"
    "$PYTHON_BIN" mnist_mlp.py --task "$TASK" --mlp_width "$width" --seed "$seed" --train

    for shuffle in false true; do
      run_args=(--task "$TASK" --mlp_width "$width" --seed "$seed")
      if [[ "$shuffle" == "true" ]]; then
        run_args+=(--shuffle)
      fi
      echo "Running clean explanations: width=${width}, seed=${seed}, shuffle=${shuffle}"
      "$PYTHON_BIN" mnist_mlp.py "${run_args[@]}" --name explanations

      for eps in "${EPSILONS[@]}"; do
        echo "Running adversarial comparison: width=${width}, seed=${seed}, shuffle=${shuffle}, eps=${eps}"
        "$PYTHON_BIN" mnist_mlp.py "${run_args[@]}" --name adversarial_robustness --adv_eps "$eps"
      done
    done
  done
done

echo "All MNIST MLP experiments completed."