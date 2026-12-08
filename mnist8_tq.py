"""MNIST8 task: 8-class MNIST (digits 0-7) on an 8-qubit VQC, counterpart of seer_tq.py.

Ports the MNIST global-explanations experiment of CARs_original and adds the quantum
concept importance (QCI). All task settings live in Arguments.py under task 'MNIST8'.
"""
import os
import torch
import argparse
import logging
import pandas as pd
import numpy as np
import random
import shutil

from utils.dataset import MNIST8Dataset, generate_mnist8_concept_dataset
from models.FusionModel import QNet, single_enta_to_design
from pathlib import Path
from torch.utils.data import DataLoader
from utils.plot import plot_global_explanation
from explanations.concept import CAR
from utils.quantum_circuit_helpers import (
    TaskConceptModelWrapper,
    _compute_head_pullback_coefficients_per_class,
    _select_top_observable_indices,
    load_or_generate_circuits,
    resolve_device,
)
from tqdm import tqdm
from Arguments import Arguments

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# Per-task locations, parallel to the SEER task.
DATA_DIR = Path.cwd() / "data" / "mnist8"
WEIGHT_ROOT = Path.cwd() / "models" / "weights" / "mnist8_tq"
RESULT_ROOT = Path.cwd() / "results" / "mnist8_tq"


def _load_mnist8_data(task_args, data_dir: Path) -> tuple[MNIST8Dataset, MNIST8Dataset]:
    train_data = MNIST8Dataset(data_dir, train=True, digits=task_args.digits_of_interest)
    test_data = MNIST8Dataset(data_dir, train=False, digits=task_args.digits_of_interest)
    return train_data, test_data


def _load_mnist8_concept_model(
    task_args,
    design,
    random_seed: int,
    repr_mode: str,
    weight_path: Path,
    shuffle: bool,
    device: torch.device,
    concept_layer: int,
    random_top_n: int | None = None,
) -> TaskConceptModelWrapper:
    """Build the VQC and wrap it for concept analysis.

    shuffle=False loads the trained weights; shuffle=True keeps the random initialization
    (untrained control).
    """
    if design is None:
        raise ValueError("design must be provided to _load_mnist8_concept_model().")

    base_model = QNet(task_args, design)
    if not shuffle:
        base_model.load_state_dict(torch.load(weight_path, map_location="cpu"), strict=False)
    else:
        logging.info("Using a randomly initialized (untrained) model: --shuffle is set.")
    base_model.to(device)
    base_model.eval()

    return TaskConceptModelWrapper(
        base_model,
        repr_mode=repr_mode,
        random_seed=random_seed,
        pullback_target_mode="z_sum",
        random_top_n=random_top_n,
        concept_layer=concept_layer,
    )


def train_model(
    task_args,
    random_seed: int,
    batch_size: int,
    model_name: str,
    design,
    model_dir: Path = WEIGHT_ROOT,
    data_dir: Path = DATA_DIR,
):
    if design is None:
        raise ValueError("design must be provided to train_model().")
    # Train each circuit only once: if its weights already exist, skip training and reuse them.
    weight_path = model_dir / model_name / "vqc_model.pt"
    if weight_path.exists():
        logging.info(
            f"Weights for {model_name} already exist at {weight_path}; "
            "skipping training and reusing them."
        )
        return
    torch.manual_seed(random_seed)
    device = resolve_device(task_args.device)
    logging.info(f"Now fitting a MNIST8 classifier on {device}")

    model_dir = model_dir / model_name
    # Train in a temporary dir; model_dir is created only when training finishes,
    # so an interrupted run never leaves partial weights that would be reused later.
    tmp_dir = model_dir.parent / f"{model_name}_in_progress"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)

    train_data, test_data = _load_mnist8_data(task_args, data_dir)
    # As in CARs_original: shuffled training batches, all training images of the digits.
    train_loader = DataLoader(train_data, batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size, shuffle=False)

    model = QNet(task_args, design)
    try:
        model.fit(
            device,
            train_loader,
            test_loader,
            tmp_dir,
            n_epoch=task_args.n_epochs,
            patience=task_args.patience,
        )
        os.makedirs(model_dir, exist_ok=True)
        os.replace(tmp_dir / "vqc_model.pt", model_dir / "vqc_model.pt")
        logging.info(f"Training finished; weights saved in {model_dir}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def global_explanations(
    task_args,
    circuit_idx: int,
    random_seed: int,
    batch_size: int,
    plot: bool,
    model_name: str,
    design,
    shuffle: bool,
    repr_mode: str = "pullback",
    data_dir: Path = DATA_DIR,
    save_dir: Path = RESULT_ROOT / "global_explanations",
    weight_dir: Path = WEIGHT_ROOT,
):
    """Region scores: fraction of the test images of each digit that fall in each concept region."""
    torch.manual_seed(random_seed)
    device = resolve_device(task_args.device)
    concept_to_class = task_args.concept_to_class
    concept_names = list(concept_to_class.keys())
    top_n = int(task_args.pullback_top_n)

    if not save_dir.exists():
        os.makedirs(save_dir)

    train_data, test_data = _load_mnist8_data(task_args, data_dir)
    test_loader = DataLoader(test_data, batch_size)

    model = _load_mnist8_concept_model(
        task_args,
        design,
        random_seed,
        repr_mode=repr_mode,
        weight_path=weight_dir / model_name / "vqc_model.pt",
        shuffle=shuffle,
        device=device,
        concept_layer=task_args.concept_layer,
        random_top_n=top_n,
    )

    test_loss, test_acc = model.model.test_epoch(device, test_loader)
    logging.info(f"Circuit {circuit_idx}: test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")

    # Fit one CAR (RBF SVM) per concept on the training-set concept examples.
    car_classifiers = [CAR(device, batch_size) for _ in concept_names]
    concept_pullback_indices = [None for _ in concept_names]
    for concept_id, concept_name in enumerate(concept_names):
        logging.info(f"Now fitting a CAR classifier for concept {concept_name}")
        X_train, C_train = generate_mnist8_concept_dataset(
            train_data, concept_to_class[concept_name], task_args.concept_set_size, random_seed
        )
        if repr_mode == "pullback":
            # Concept basis: top-n Paulis of the pulled-back readout on the positive examples.
            x_concept_pos = X_train[C_train == 1]
            selected_idx, selected_names = _select_top_observable_indices(
                model,
                x_concept_pos.numpy().astype(np.float32, copy=False),
                repr_mode=repr_mode,
                random_seed=int(random_seed),
                top_n=top_n,
                target_mode=model.pullback_target_mode,
                aggregate="mean_abs",
            )
            model.set_pullback_observables(selected_idx)
            concept_pullback_indices[concept_id] = np.asarray(selected_idx, dtype=np.int64)
            logging.info(f"{concept_name}: selected pullback observables {selected_names}")
        H_train = model.input_to_representation(X_train).detach().cpu().numpy()
        car_classifiers[concept_id].fit(H_train, C_train.numpy())

    logging.info("Producing global explanations for the test set")
    results_data = []
    for X_test, Y_test in tqdm(test_loader, unit="batch", leave=False):
        if repr_mode == "pullback":
            pred_concepts = []
            for concept_id, car in enumerate(car_classifiers):
                model.set_pullback_observables(concept_pullback_indices[concept_id])
                h_test_concept = model.input_to_representation(X_test).detach().cpu().numpy()
                pred_concepts.append(car.predict(h_test_concept))
        else:
            H_test = model.input_to_representation(X_test).detach().cpu().numpy()
            pred_concepts = [car.predict(H_test) for car in car_classifiers]
        digits = [task_args.digits_of_interest[int(label)] for label in Y_test]
        # Same row layout as CARs_original: TCAR prediction and ground truth per test image.
        results_data += [
            ["TCAR", digit] + [int(pred_concept[example_id]) for pred_concept in pred_concepts]
            for example_id, digit in enumerate(digits)
        ]
        results_data += [
            ["True Prop.", digit]
            + [int(digit in concept_to_class[concept_name]) for concept_name in concept_names]
            for digit in digits
        ]
    results_df = pd.DataFrame(results_data, columns=["Method", "Class"] + concept_names)
    logging.info(f"Saving results in {save_dir}")
    results_df.to_csv(save_dir / "metrics.csv", index=False)
    if plot:
        plot_global_explanation(save_dir, f"mnist8_{repr_mode}")

    # Class x concept score matrices and their correlation (TCAR vs. ground truth).
    tcar_scores = results_df[results_df.Method == "TCAR"].groupby("Class")[concept_names].mean()
    true_scores = results_df[results_df.Method == "True Prop."].groupby("Class")[concept_names].mean()
    correlation = float(
        np.corrcoef(tcar_scores.to_numpy().ravel(), true_scores.to_numpy().ravel())[0, 1]
    )
    logging.info(f"Circuit {circuit_idx}: TCAR-True Prop. correlation = {correlation:.3f}")
    return {"scores": tcar_scores, "correlation": correlation}


def quantum_concept_importance(
    task_args,
    circuit_idx: int,
    random_seed: int,
    batch_size: int,
    model_name: str,
    design,
    shuffle: bool,
    repr_mode: str = "pullback",
    data_dir: Path = DATA_DIR,
    save_dir: Path = RESULT_ROOT / "quantum_concept_importance",
    weight_dir: Path = WEIGHT_ROOT,
):
    """QCI per (class, concept): alignment of the class-k decision direction with O_C,
    averaged over all test images."""
    torch.manual_seed(random_seed)
    device = resolve_device(task_args.device)
    concept_to_class = task_args.concept_to_class
    concept_names = list(concept_to_class.keys())
    digits = list(task_args.digits_of_interest)
    top_n = int(task_args.pullback_top_n)

    if not save_dir.exists():
        os.makedirs(save_dir)

    train_data, test_data = _load_mnist8_data(task_args, data_dir)
    test_loader = DataLoader(test_data, batch_size)

    # Keep the pullback feature path active even when repr_mode='random', so that one shared
    # random observable subset can be set explicitly for all concepts (as in seer_tq.py).
    model = _load_mnist8_concept_model(
        task_args,
        design,
        random_seed,
        repr_mode="pullback",
        weight_path=weight_dir / model_name / "vqc_model.pt",
        shuffle=shuffle,
        device=device,
        concept_layer=task_args.concept_layer,
    )

    test_loss, test_acc = model.model.test_epoch(device, test_loader)
    logging.info(f"Circuit {circuit_idx}: test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")

    shared_random_idx = None
    if repr_mode == "random":
        shared_random_idx, shared_random_names = _select_top_observable_indices(
            model,
            train_data.X[:1].numpy(),
            repr_mode="random",
            random_seed=int(random_seed),
            top_n=top_n,
            target_mode="z_sum",
            aggregate="mean_abs",
        )
        shared_random_idx = np.asarray(shared_random_idx, dtype=np.int64)
        logging.info(f"Shared random observables for all concepts: {shared_random_names}")

    # Concept side: basis B_C and concept observable O_C (linear SVM coefficients).
    concept_pullback_indices = []
    concept_observable_coeffs = []
    for concept_name in concept_names:
        logging.info(f"Building O_C for concept {concept_name} using linear SVM")
        X_train, C_train = generate_mnist8_concept_dataset(
            train_data, concept_to_class[concept_name], task_args.concept_set_size, random_seed
        )

        if repr_mode == "pullback":
            x_concept_pos = X_train[C_train == 1]
            selected_idx, _ = _select_top_observable_indices(
                model,
                x_concept_pos.numpy().astype(np.float32, copy=False),
                repr_mode="pullback",
                random_seed=int(random_seed),
                top_n=top_n,
                target_mode="z_sum",
                aggregate="mean_abs",
            )
            selected_idx = np.asarray(selected_idx, dtype=np.int64)
        elif repr_mode == "random":
            selected_idx = shared_random_idx
        else:
            raise ValueError(
                "quantum_concept_importance expects repr_mode in {'pullback', 'random'}."
            )

        model.set_pullback_observables(selected_idx)
        concept_pullback_indices.append(selected_idx)

        H_train = model.input_to_representation(X_train).detach().cpu().numpy()
        car = CAR(device, batch_size, kernel="linear")
        car.fit(H_train, C_train.numpy())
        concept_observable_coeffs.append(
            np.asarray(car.classifier.coef_, dtype=np.float32).reshape(-1)
        )

    # Decision side: for every class k, pull back the head direction
    # W[k] - mean(W[other classes]) and align it with O_C, on every test image.
    concept_scores = {concept_name: [] for concept_name in concept_names}
    for X_test, _Y_test in tqdm(test_loader, unit="batch", leave=False):
        eff_coeff_full, _ = _compute_head_pullback_coefficients_per_class(
            model,
            X_test.numpy().astype(np.float32, copy=False),
        )  # [batch, n_classes, n_observables]

        for concept_id, concept_name in enumerate(concept_names):
            o_eff = eff_coeff_full[:, :, concept_pullback_indices[concept_id]]
            o_c = concept_observable_coeffs[concept_id]

            denom = np.linalg.norm(o_eff, axis=2) * max(np.linalg.norm(o_c), 1e-12)
            denom = np.maximum(denom, 1e-12)
            alpha = np.einsum("bki,i->bk", o_eff, o_c) / denom
            concept_scores[concept_name].append(alpha.astype(np.float32, copy=False))

    # Class x concept QCI matrix: mean over all test images.
    qci_df = pd.DataFrame(
        {
            concept_name: np.concatenate(concept_scores[concept_name], axis=0).mean(axis=0)
            for concept_name in concept_names
        },
        index=pd.Index(digits, name="Class"),
    )
    truth = np.array(
        [[int(digit in concept_to_class[name]) for name in concept_names] for digit in digits]
    )
    correlation = float(np.corrcoef(qci_df.to_numpy().ravel(), truth.ravel())[0, 1])
    logging.info(f"Circuit {circuit_idx}: QCI-True Prop. correlation = {correlation:.3f}")

    logging.info(f"Saving quantum concept importance results in {save_dir}")
    qci_df.to_csv(save_dir / "metrics.csv")
    return {"scores": qci_df, "correlation": correlation}


def train_circuit(circuits, args, task_args, weight_root: Path):
    for circuit_idx, (single, enta) in enumerate(circuits, start=1):
        arch_code = [task_args.n_qubits, task_args.n_layers]
        design = single_enta_to_design(single, enta, arch_code)

        model_name = f"model_{args.latent_dim}_circuit_{circuit_idx}"

        logging.info(
            f"Running MNIST8 experiment {circuit_idx}/{len(circuits)} with model {model_name}"
        )

        train_model(
            task_args,
            args.seed,
            args.batch_size,
            model_name=model_name,
            design=design,
            model_dir=weight_root,
        )


def _aggregate(circuits, model_root: Path, args, task_args, weight_root: Path, kind: str):
    """Run one analysis for every circuit and save the aggregate class x concept CSV."""
    concept_names = list(task_args.concept_to_class.keys())
    all_frames = []
    for circuit_idx, (single, enta) in enumerate(circuits, start=1):
        arch_code = [task_args.n_qubits, task_args.n_layers]
        design = single_enta_to_design(single, enta, arch_code)
        model_name = f"model_{args.latent_dim}_circuit_{circuit_idx}"

        if kind == "global":
            logging.info(
                f"Running global explanations for circuit {circuit_idx}/{len(circuits)} with model {model_name}"
            )
            stats = global_explanations(
                task_args,
                circuit_idx,
                args.seed,
                args.batch_size,
                args.plot,
                model_name=model_name,
                design=design,
                shuffle=args.shuffle,
                repr_mode=args.repr,
                save_dir=model_root / "global_explanations" / f"mnist8_global_{circuit_idx}",
                weight_dir=weight_root,
            )
        else:
            logging.info(
                f"Running quantum concept importance for circuit {circuit_idx}/{len(circuits)} with model {model_name}"
            )
            stats = quantum_concept_importance(
                task_args,
                circuit_idx,
                args.seed,
                args.batch_size,
                model_name=model_name,
                design=design,
                shuffle=args.shuffle,
                repr_mode=args.repr,
                save_dir=model_root / "quantum_concept_importance" / f"circuit_{circuit_idx}",
                weight_dir=weight_root,
            )

        # One row per (circuit, class); the correlation is the same for all rows of a circuit.
        frame = stats["scores"].reset_index().rename(columns={"Class": "class"})
        frame.insert(0, "circuit_id", circuit_idx)
        frame["corr_with_truth"] = stats["correlation"]
        all_frames.append(frame)

    columns = ["circuit_id", "class"] + concept_names + ["corr_with_truth"]
    if not all_frames:
        return pd.DataFrame(columns=columns)
    result_df = pd.concat(all_frames, ignore_index=True)[columns]
    prefix = "all_circuits" if kind == "global" else "qci_all_circuits"
    result_df.to_csv(
        model_root / f"{prefix}_{args.repr}_seed_{args.seed}_shuffle_{args.shuffle}.csv",
        index=False,
    )
    return result_df


def aggregate_global_explanations(circuits, model_root: Path, args, task_args, weight_root: Path):
    return _aggregate(circuits, model_root, args, task_args, weight_root, kind="global")


def aggregate_quantum_concept_importance(circuits, model_root: Path, args, task_args, weight_root: Path):
    return _aggregate(circuits, model_root, args, task_args, weight_root, kind="qci")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    # Task settings (model structure, device, experiment hyper-parameters) come from Arguments.py.
    mnist8_args = Arguments(task="MNIST8", fold=1)

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=mnist8_args.batch_size)
    # Only used in the weight folder name model_<latent_dim>_circuit_<id>, as in seer_tq.py.
    parser.add_argument("--latent_dim", type=int, default=50)
    parser.add_argument("--repr", type=str, default="pullback", choices=["pullback", "random"])
    parser.add_argument("--train", action="store_true", default=False)
    parser.add_argument("--shuffle", action="store_true", default=False)
    parser.add_argument("--plot", action="store_true", default=True)
    args = parser.parse_args()

    # The circuit cache is stored per task (data/mnist8/) and generated if missing.
    cache_path = DATA_DIR / "random_circuits.json"
    circuits = load_or_generate_circuits(
        cache_path, mnist8_args.n_qubits, mnist8_args.n_layers, mnist8_args.n_circuits
    )
    circuits = circuits[:mnist8_args.n_circuits_used]

    if args.train:
        train_circuit(circuits, args, mnist8_args, WEIGHT_ROOT)

    aggregate_global_explanations(circuits, RESULT_ROOT, args, mnist8_args, WEIGHT_ROOT)
    aggregate_quantum_concept_importance(circuits, RESULT_ROOT, args, mnist8_args, WEIGHT_ROOT)
