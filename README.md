# Quantum-Concept

Briefly: this repository runs concept-based analysis on a variational quantum classifier (VQC) and reports two families of explanations. Two tasks are available: SEER (survival, 6 qubits) and MNIST8 (digits 0-7, 8 qubits).

- Global concept explanations (how concept activation relates to outcome classes)
- Quantum concept importance (alignment between concept observables and decision observables)

## Repository layout

- `seer_tq.py`: entry point of the SEER task
- `mnist8_tq.py`: entry point of the MNIST8 task
- `run_<task>_experiments_random.sh`: batch runs with representation mode = random (`<task>` = `seer` or `mnist8`)
- `run_<task>_experiments_pullback.sh`: batch runs with representation mode = pullback
- `Arguments.py`: per-task settings (see below)
- `models/`: model code; trained weights are stored per task in `models/weights/<task>/`
- `utils/`: dataset loading, metrics, plotting, and quantum-circuit helpers
- `explanations/`: concept and feature explanation methods
- `data/`: per-task input data and random circuit definitions (`data/<task>/`)
- `results/`: per-task experiment outputs (`results/<task>/`)

Paths used by each task:

| | SEER | MNIST8 |
|---|---|---|
| Data and circuits | `data/seer/` | `data/mnist8/` |
| Weights | `models/weights/seer_tq/` | `models/weights/mnist8_tq/` |
| Results | `results/seer_tq/` | `results/mnist8_tq/` |

- `random_circuits.json` is generated automatically in the data folder if missing (10 circuits).
- Weights are stored as `model_<latent_dim>_circuit_<id>/vqc_model.pt`.
- MNIST is downloaded to `data/mnist8/` if missing.

## Task settings

`Arguments.py` holds one block per task (`task == 'SEER'`, `task == 'MNIST8'`); each entry script loads its own block. A block sets:

- the model structure: `n_qubits`, `n_layers`, `input_dim`, `n_classes`
- `device`: `'cpu'` or `'cuda'` (falls back to cpu if CUDA is unavailable); used for training and analysis
- the experiment hyper-parameters: `n_epochs`, `patience`, `concept_layer`, `pullback_top_n`, `concept_set_size`, `n_circuits` (generated), `n_circuits_used` (trained and analysed, currently 1)
- MNIST8 only: `digits_of_interest`, `batch_size`, `concept_to_class` (Loop, Vertical Line, Horizontal Line, Curvature)

## Requirements

- Python 3.10+ (Python 3.11 recommended)
- Install project dependencies in your environment (torch, torchquantum, qiskit, qiskit-aer, numpy, pandas, scikit-learn, imbalanced-learn, tqdm, etc.)

## How to run experiments

Run from the repository root. The scripts do not train: train the models first (see next section).

1. Random representation experiments

 bash run_seer_experiments_random.sh
 bash run_mnist8_experiments_random.sh

1. Pullback representation experiments

 bash run_seer_experiments_pullback.sh
 bash run_mnist8_experiments_pullback.sh

- The seed list is controlled inside each script via the SEEDS array.
- Each script runs both configurations for every seed: shuffle = false and shuffle = true.
- shuffle = false loads the trained weights and fails if they are missing.
- shuffle = true ignores the weights and uses a randomly initialized (untrained) model.

## Train models from scratch

Training is enabled by the `--train` flag. It does not depend on `--repr`, so one run is enough.

Run from the repository root:

 python3 seer_tq.py --repr pullback --seed 20 --train
 python3 mnist8_tq.py --repr pullback --seed 20 --train

This trains every circuit that has no weights yet, then runs the explanations.

Notes:

- Weights are saved as `vqc_model.pt` under `models/weights/<task>_tq/model_<latent_dim>_circuit_<id>/`.
- Each circuit is trained once. If its weights already exist, training is skipped and the weights are reused (a message is logged), also when `--repr` or `--seed` differs.
- To retrain a circuit, delete its `model_<latent_dim>_circuit_<id>/` folder.
- Weights are matched to circuits by index only. If a task's `random_circuits.json` changes, delete its old weights first.
- An interrupted training run leaves no weights behind, so that circuit is trained from scratch next time.

## What gets generated

Outputs are written under `results/<task>_tq/` (weights are not stored here).

For each run, the key aggregate CSV files are:

- `all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`
- `qci_all_circuits_<repr>_seed_<seed>_shuffle_<bool>.csv`

Per-circuit detailed files are also saved:

- Global explanations: `results/<task>_tq/global_explanations/<task>_global_<circuit_id>/metrics.csv`
- Quantum concept importance: `results/<task>_tq/quantum_concept_importance/circuit_<circuit_id>/metrics.csv`

The per-circuit files are overwritten by every run; only the aggregate CSV files are kept per configuration.

## How to read results (SEER)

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

## How to read results (MNIST8)

Both aggregate files have one row per (circuit, digit class) and one column per concept.

1. Global explanations summary (`all_circuits_...csv`)

- Each value is the fraction of test images of that digit that fall in the concept region.
- `corr_with_truth`: correlation of these scores with the ground truth (1 if the digit has the concept, else 0), per circuit.

1. Quantum concept importance summary (`qci_all_circuits_...csv`)

- Each value is the alignment between the concept observable and the decision direction of that class (its head weights minus the mean of the other classes), averaged over all test images.
- Expected sign: positive if the digit has the concept, negative otherwise. `corr_with_truth` summarises this per circuit.

## Checking the fast analysis code

The pullback and concept-coordinate computations are batched (and run on `device`). To compare them with the original per-sample implementation:

 python3 -m utils.check_batched_helpers

## Practical comparison workflow

To compare random vs pullback:

- Match the same seed and shuffle setting
- Compare `all_circuits_random_seed_...` against `all_circuits_pullback_seed_...`
- Compare `qci_all_circuits_random_seed_...` against `qci_all_circuits_pullback_seed_...`
- Then inspect per-circuit folders for circuits with large differences.
