# Quantum-Concept

Briefly: this repository runs concept-based analysis on variational quantum classifiers (VQCs) for SEER and MNIST, and reports two families of explanations:

- Global concept explanations (how concept activation relates to outcome classes)
- Quantum concept importance (alignment between concept observables and decision observables)
- Adversarial robustness analysis for MNIST

The default MNIST task is MNIST10 (digits 0-9, 10 qubits, 4 VQC layers). MNIST8 (digits 0-7, 8 qubits) is also supported.

## Repository layout

- `seer_tq.py`: SEER experiment entry point
- `mnist_tq.py`: MNIST10 / MNIST8 experiment entry point
- `models/FusionModel_new.py`: task-sized model extensions; the original `FusionModel.py` is kept
- `utils/quantum_circuit_helpers_new.py`: batched helpers for CPU and GPU; the original helper is kept
- `run_seer_experiments_random.sh` / `run_seer_experiments_pullback.sh`: SEER batch runs
- `run_mnist_experiments_random.sh` / `run_mnist_experiments_pullback.sh`: MNIST batch runs
- `run_mnist_experiments_adversarial.sh`: MNIST adversarial robustness, default bound
- `run_mnist_experiments_adversarial_eps_sweep.sh`: MNIST adversarial robustness, larger bounds
- `mnist_mlp.py` / `run_mnist_mlp_experiments.sh`: MNIST10 MLP comparison against the VQC
- `Arguments.py`: model dimensions, device and experiment settings for each task
- `models/`: model code and stored weights
- `utils/`: datasets, metrics, plotting, quantum-circuit helpers and adversarial attack
- `explanations/`: concept and feature explanation methods
- `data/`: MNIST files and task-specific random circuit definitions
- `results/`: generated experiment outputs

## Requirements

- Python 3.10+ (Python 3.11 recommended)
- Install project dependencies in your environment (torch, numpy, pandas, scikit-learn, imbalanced-learn, tqdm, etc.)

## How to run experiments

Run from the repository root. The SEER scripts run both `shuffle=false` (trained model) and `shuffle=true` (untrained model) for each seed.

1. Random representation experiments

 bash run_seer_experiments_random.sh

1. Pullback representation experiments

 bash run_seer_experiments_pullback.sh

- The seed list is controlled inside each script via the `SEEDS` array.
- MNIST scripts default to MNIST10. To run MNIST8, use `TASK=mnist8 bash run_mnist_experiments_pullback.sh` (the same setting works for the other MNIST scripts).
- Each task writes circuit, weight and result files under its own directory; MNIST paths also include the qubit and layer counts.

## Train models from scratch

If you want to train VQC models from scratch before running explanations, this repository supports it via the `--train` flag.

Run from the repository root:

1. Train the SEER classifier and run both explanations

 python3 seer_tq.py --repr pullback --seed 20 --train

1. Train MNIST10 (the default) and run both explanations

 python3 mnist_tq.py --repr pullback --seed 20 --train

1. Train MNIST8 instead

 python3 mnist_tq.py --task mnist8 --repr pullback --seed 20 --train

Notes:

- Weights are saved under `models/weights/seer_tq/` or `models/weights/<task>_tq/q<Q>_l<L>/`.
- If a circuit already has weights, `--train` reports that they exist and skips training; it does not continue training them.
- MNIST uses the official 60,000 training images as 50,000 training and 10,000 validation images, plus the untouched 10,000-image test set. For MNIST8, digits are filtered after this split: 40,167 / 8,033 / 8,017 images.
- MNIST validation accuracy selects the checkpoint and controls early stopping. The test set is evaluated after training and used for the explanation results.
- MNIST concept examples are drawn from the training split only.
- Missing MNIST IDX files are downloaded and extracted automatically through torchvision under `data/mnist/MNIST/raw/`.
- Edit `Arguments.py` to change qubits, layers, digits, device, or experiment settings. `device` can be `cpu` or `cuda`; unavailable CUDA falls back to CPU.

## What gets generated

SEER outputs are written under `results/seer_tq/`. MNIST outputs are written under `results/<task>_tq/q<Q>_l<L>/`.

For each run, the key aggregate CSV files are:

- `all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`
- `qci_all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`

Per-circuit detailed files are also saved:

- Global explanations: `results/seer_tq/global_explanations/seer_global_<circuit_id>/metrics.csv`
- Quantum concept importance: `results/seer_tq/quantum_concept_importance/circuit_<circuit_id>/metrics.csv`

MNIST per-circuit files are also written under `global_explanations/`, `quantum_concept_importance/`, and `adversarial_robustness/`. The adversarial `metrics.csv` contains per-image concept predictions for each adversarial proportion and is overwritten by the next run of that circuit.

MNIST aggregate files are:

- `all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`: global explanation scores by digit and concept, with `corr_with_truth`.
- `qci_all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`: QCI scores by digit and concept, with `corr_with_truth`.
- `adv_all_circuits_<repr>_seed_<seed>_shuffle_<bool>_eps_<eps>.csv`: accuracy, changed-prediction share and correlations for each adversarial proportion.
- `adv_stability_all_circuits_<repr>_seed_<seed>_shuffle_<bool>_eps_<eps>.csv`: concept-score changes and agreement on prediction-flipped / unflipped images.

The first generated circuit for each task is full: every qubit has a data gate and U3 gate in each layer, and CU3 gates connect qubits in a ring. The remaining circuits are random. SEER caches circuits at `data/seer/random_circuits.json`; MNIST caches them at `data/<task>/q<Q>_l<L>/random_circuits.json`. Later runs reuse the cache.

## How to read results

1. Global explanations summary (SEER)

- File pattern: `all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`
- Rows: one row per circuit
- Columns grade 1 ... grade 5: each value is a pair [die_score, survive_score]
- Interpretation: larger die_score than survive_score suggests that concept activation is more associated with the die class for that circuit.

1. Quantum concept importance summary (SEER)

- File pattern: `qci_all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`
- Rows: one row per circuit
- Columns grade 1 ... grade 5: scalar HS-alignment-like score per concept
- Interpretation: larger positive values indicate stronger alignment between concept observable and decision-side effective observable.

1. Per-circuit metrics

- Global per-circuit `metrics.csv`: instance-level concept predictions and class labels used to build summary scores.
- QCI per-circuit `metrics.csv`: concept-wise alignment scores for that specific circuit.

For MNIST, each row in the aggregate CSV is one circuit and digit. The concept columns contain the fraction of that digit's images in a concept region, or the QCI value. `corr_with_truth` is the Pearson correlation between the 8x4 or 10x4 score matrix and the digit-to-concept ground truth.

## MNIST adversarial robustness

Run the default perturbation bound (`adv_eps = 0.1`) or the larger-bound scan:

 bash run_mnist_experiments_adversarial.sh
 bash run_mnist_experiments_adversarial_eps_sweep.sh

- The first script runs random and pullback representations and trained / untrained models at seed 1.
- The second script scans bounds 0.2, 0.3 and 0.5 with both representations and trained / untrained models at seed 1.
- Each script uses MNIST10 by default; set `TASK=mnist8` to use MNIST8.
- The scripts do not train. Train the selected task first for the `shuffle=false` runs.
- One command can be run directly, for example: `python3 mnist_tq.py --task mnist10 --name adversarial_robustness --repr pullback --seed 1 --adv_eps 0.3`.
- The experiment reports accuracy, changed predictions, TCAR / `O_C` / QCI correlation with the known digit concepts, and per-image stability. Read correlations together with accuracy and prediction changes.

## MNIST10 classical MLP comparison

Run the standalone MLP comparison from the repository root:

```bash
bash run_mnist_mlp_experiments.sh
```

- The script trains width-10 (main) and width-4 (parameter-matched supplement) MLPs at seed 1, then evaluates trained and randomly initialized models.
- The MLP keeps the VQC experiment's `784 -> 40` input layer, 4 intermediate layers with `tanh`, and 10-class readout; it compares RBF concept-region scores and a linear concept probe, not QCI.
- It runs the existing adversarial bounds 0.1, 0.2, 0.3 and 0.5. Add seed values in the script's `SEEDS` array to run additional independently trained MLPs.
- Weights are stored under `models/weights/mnist10_mlp/`; score and adversarial CSVs are stored under `results/mnist10_mlp/`. The command does not change or reuse VQC weights.

## Practical comparison workflow

To compare random vs pullback:

- Match the same seed and shuffle setting
- Compare `all_circuits_random_seed_...` against `all_circuits_pullback_seed_...`
- Compare `qci_all_circuits_random_seed_...` against `qci_all_circuits_pullback_seed_...`
- Then inspect per-circuit folders for circuits with large differences.

To check the batched helper implementation against the original formulas on CPU and GPU:

 python3 -m utils.check_batched_helpers
