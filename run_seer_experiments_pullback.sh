#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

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

SEEDS=(1 10) # 20 30 40)

for seed in "${SEEDS[@]}"; do
  for shuffle in false true; do
    run_name="seed_${seed}_shuffle_${shuffle}"
    echo "=================================================="
    echo "Running experiment: ${run_name}"
    echo "=================================================="

    if [[ "$shuffle" == "true" ]]; then
      "$PYTHON_BIN" seer_tq.py --name "$run_name" --seed "$seed" --shuffle --repr pullback
    else
      "$PYTHON_BIN" seer_tq.py --name "$run_name" --seed "$seed" --repr pullback
    fi
  done
done

echo "All experiments completed."
