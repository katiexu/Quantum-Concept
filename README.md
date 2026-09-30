# Quantum-Concept

Briefly: this repository runs concept-based analysis on a variational quantum classifier (VQC) for the SEER dataset, and reports two families of explanations:

- Global concept explanations (how concept activation relates to outcome classes)
- Quantum concept importance (alignment between concept observables and decision observables)

## Repository layout

- `seer_tq.py`: main experiment entry point
- `run_experiments_random.sh`: batch runs with representation mode = random
- `run_experiments_pullback.sh`: batch runs with representation mode = pullback
- `models/`: model code and stored weights
- `utils/`: dataset loading, metrics, plotting, and quantum-circuit helpers
- `explanations/`: concept and feature explanation methods
- `data/`: input data and random circuit definitions
- `results/`: generated experiment outputs

## Requirements

- Python 3.10+ (Python 3.11 recommended)
- Install project dependencies in your environment (torch, numpy, pandas, scikit-learn, imbalanced-learn, tqdm, etc.)

## How to run experiments

Run from the repository root.

1. Random representation experiments

 bash run_experiments_random.sh

1. Pullback representation experiments

 bash run_experiments_pullback.sh

- The seed list is controlled inside each script via the SEEDS array.
- Each script runs both configurations for every seed: shuffle = false and shuffle = true.

## Train models from scratch

If you want to train VQC models from scratch before running explanations, this repository supports it via the `--train` flag.

Run from the repository root:

1. Train + evaluate with pullback representation

 python3 seer_tq.py --repr pullback --seed 20 --train

1. Train + evaluate with random representation

 python3 seer_tq.py --repr random --seed 20 --train

Notes:

- Training checkpoints are saved as `vqc_model.pt` under `results/seer_tq/model_<latent_dim>_circuit_<id>/`.
- During explanation-only runs (without `--train`), the script uses existing weights when available.

## What gets generated

Outputs are written under `results/seer_tq/`.

For each run, the key aggregate CSV files are:

- `all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`
- `qci_all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`

Per-circuit detailed files are also saved:

- Global explanations: `results/seer_tq/global_explanations/seer_global_<circuit_id>/metrics.csv`
- Quantum concept importance: `results/seer_tq/quantum_concept_importance/circuit_<circuit_id>/metrics.csv`

## How to read results

1. Global explanations summary

- File pattern: `all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`
- Rows: one row per circuit
- Columns grade 1 ... grade 5: each value is a pair [die_score, survive_score]
- Interpretation: larger die_score than survive_score suggests that concept activation is more associated with the die class for that circuit.

1. Quantum concept importance summary

- File pattern: `qci_all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`
- Rows: one row per circuit
- Columns grade 1 ... grade 5: scalar HS-alignment-like score per concept
- Interpretation: larger positive values indicate stronger alignment between concept observable and decision-side effective observable.

1. Per-circuit metrics

- Global per-circuit `metrics.csv`: instance-level concept predictions and class labels used to build summary scores.
- QCI per-circuit `metrics.csv`: concept-wise alignment scores for that specific circuit.

## Practical comparison workflow

To compare random vs pullback:

- Match the same seed and shuffle setting
- Compare `all_circuits_random_seed_...` against `all_circuits_pullback_seed_...`
- Compare `qci_all_circuits_random_seed_...` against `qci_all_circuits_pullback_seed_...`
- Then inspect per-circuit folders for circuits with large differences.
