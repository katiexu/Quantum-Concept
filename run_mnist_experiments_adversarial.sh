#!/usr/bin/env bash
# [MOD] MNIST task adversarial experiment (TCAR Appendix G), default bound; TASK defaults to mnist10.
# Does not train: train weights first (needed for shuffle=false).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
TASK="${TASK:-mnist10}"

# Allow override via PYTHON_BIN; otherwise prefer python3 and fall back to python.
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "Error: no Python interpreter found. Install python3 or set PYTHON_BIN." >&2
    exit 1
  fi
fi

REPRS=(pullback random)
# [ORIG] SEEDS=(1 10) # 20 30 40)
# [MOD] Single seed. To run several seeds, list them separated by spaces, e.g. SEEDS=(1 10 20);
# every seed is run with shuffle=false and shuffle=true. All seeds reuse the same trained weights.
SEEDS=(1)

for repr in "${REPRS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for shuffle in false true; do
      run_name="repr_${repr}_seed_${seed}_shuffle_${shuffle}"
      echo "=================================================="
      echo "Running experiment: ${run_name}"
      echo "=================================================="

      if [[ "$shuffle" == "true" ]]; then
        "$PYTHON_BIN" mnist_tq.py --task "$TASK" --name adversarial_robustness --seed "$seed" --shuffle --repr "$repr"
      else
        "$PYTHON_BIN" mnist_tq.py --task "$TASK" --name adversarial_robustness --seed "$seed" --repr "$repr"
      fi
    done
  done
done

echo "All experiments completed."
