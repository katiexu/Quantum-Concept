"""Task-configurable MNIST concept experiments for MNIST10 (default) or MNIST8."""
import os
import torch
import argparse
import logging
import pandas as pd
import numpy as np
import random
import shutil
import itertools  # [MOD] used by the summary code of adversarial_robustness (as in CARs_original)
import tempfile

from utils.dataset import MNISTDigitsDataset, generate_mnist_digits_concept_dataset
from models.FusionModel_new import QNet, single_enta_to_design
from pathlib import Path
from torch.utils.data import DataLoader
from utils.plot import plot_global_explanation
from explanations.concept import CAR
from utils.quantum_circuit_helpers_new import (
    TaskConceptModelWrapper,
    _compute_head_pullback_coefficients_per_class,
    _select_top_observable_indices,
    load_or_generate_circuits,
    resolve_device,
)
from tqdm import tqdm
from Arguments import Arguments
from utils.robustness import Attacker  # [MOD] adversarial robustness experiment

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# [MOD] Raw official MNIST files are shared; model, circuit and result paths include task shape.
DATA_DIR = Path.cwd() / "data" / "mnist"
DEFAULT_WEIGHT_ROOT = Path.cwd() / "models" / "weights" / "mnist10_tq" / "q10_l4"
DEFAULT_RESULT_ROOT = Path.cwd() / "results" / "mnist10_tq" / "q10_l4"


def _task_paths(task_args) -> tuple[Path, Path, Path]:
    task_name = task_args.task.lower()
    shape = f"q{task_args.n_qubits}_l{task_args.n_layers}"
    circuit_dir = Path.cwd() / "data" / task_name / shape
    weight_root = Path.cwd() / "models" / "weights" / f"{task_name}_tq" / shape
    result_root = Path.cwd() / "results" / f"{task_name}_tq" / shape
    return circuit_dir, weight_root, result_root


def _load_mnist_data(task_args, data_dir: Path = DATA_DIR):
    datasets = {
        split: MNISTDigitsDataset(
            data_dir,
            split,
            task_args.digits_of_interest,
            validation_size=task_args.validation_size,
            split_seed=task_args.split_seed,
        )
        for split in ("train", "val", "test")
    }
    return datasets["train"], datasets["val"], datasets["test"]


def _load_mnist_concept_model(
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
        raise ValueError("design must be provided to _load_mnist_concept_model().")

    base_model = QNet(task_args, design)
    if not shuffle:
        if not weight_path.exists():
            raise FileNotFoundError(f"MNIST checkpoint not found: {weight_path}; train the task first.")
        base_model.load_state_dict(torch.load(weight_path, map_location=device), strict=True)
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
    model_dir: Path = DEFAULT_WEIGHT_ROOT,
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
    logging.info(f"Now fitting a {task_args.task} classifier on {device}")

    model_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{model_name}_in_progress_", dir=model_dir))

    train_data, val_data, test_data = _load_mnist_data(task_args, data_dir)
    train_loader = DataLoader(train_data, batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size, shuffle=False)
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
            lr=task_args.learning_rate,
            val_loader=val_loader,
        )
        final_dir = model_dir / model_name
        if final_dir.exists():
            raise FileExistsError(f"Weights appeared while training: {final_dir}")
        tmp_dir.rename(final_dir)
        logging.info(f"Training finished; weights saved in {final_dir}")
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
    save_dir: Path = DEFAULT_RESULT_ROOT / "global_explanations",
    weight_dir: Path = DEFAULT_WEIGHT_ROOT,
):
    """Region scores: fraction of the test images of each digit that fall in each concept region."""
    torch.manual_seed(random_seed)
    device = resolve_device(task_args.device)
    concept_to_class = task_args.concept_to_class
    concept_names = list(concept_to_class.keys())
    top_n = int(task_args.pullback_top_n)

    if not save_dir.exists():
        os.makedirs(save_dir)

    train_data, _val_data, test_data = _load_mnist_data(task_args, data_dir)
    test_loader = DataLoader(test_data, batch_size)

    model = _load_mnist_concept_model(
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
        X_train, C_train = generate_mnist_digits_concept_dataset(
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
        plot_global_explanation(save_dir, f"{task_args.task.lower()}_{repr_mode}")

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
    save_dir: Path = DEFAULT_RESULT_ROOT / "quantum_concept_importance",
    weight_dir: Path = DEFAULT_WEIGHT_ROOT,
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

    train_data, _val_data, test_data = _load_mnist_data(task_args, data_dir)
    test_loader = DataLoader(test_data, batch_size)

    # Keep the pullback feature path active even when repr_mode='random', so that one shared
    # random observable subset can be set explicitly for all concepts (as in seer_tq.py).
    model = _load_mnist_concept_model(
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
            train_data[0][0].unsqueeze(0).numpy(),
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
        X_train, C_train = generate_mnist_digits_concept_dataset(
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


# [MOD] Adversarial robustness experiment (TCAR Appendix G), ported from adversarial_robustness
# in CARs_original/experiments/mnist.py. Kept from CARs: the loop over the adversarial
# proportions, the split / concat of every test batch, the per-image result rows and the
# score / correlation summary. Changed lines are marked [MOD]; replaced CARs lines are kept
# as [ORIG]. The signature is parallel to quantum_concept_importance.
# Added to the CARs experiment: the O_C column (sign of s_C(x), in place of TCAV), the QCI
# matrix, accuracy / changed predictions for every proportion, and a per-image stability table.
def adversarial_robustness(
    task_args,
    circuit_idx: int,
    random_seed: int,
    batch_size: int,
    model_name: str,
    design,
    shuffle: bool,
    repr_mode: str = "pullback",
    data_dir: Path = DATA_DIR,
    save_dir: Path = DEFAULT_RESULT_ROOT / "adversarial_robustness",
    weight_dir: Path = DEFAULT_WEIGHT_ROOT,
    adv_eps: float | None = None,
):
    """Concept explanations on test sets where a growing share of images is adversarial."""
    # [MOD] Device from the task settings.
    # [ORIG] device = torch.device("cpu")  # Force CPU (GPU is incompatible)
    device = resolve_device(task_args.device)
    torch.manual_seed(random_seed)
    concept_to_class = task_args.concept_to_class
    concept_names = list(concept_to_class.keys())
    digits = list(task_args.digits_of_interest)
    top_n = int(task_args.pullback_top_n)
    # [MOD] Attack settings from Arguments.py; adv_eps (--adv_eps) overrides the default bound.
    eps = float(task_args.adv_eps if adv_eps is None else adv_eps)
    n_steps = int(task_args.adv_n_steps)
    if 0 not in task_args.adv_proportions or 1 not in task_args.adv_proportions:
        raise ValueError(
            "adv_proportions must contain 0 and 1: the clean and the fully adversarial test "
            "sets are compared image by image for the stability table."
        )
    # Ground truth: 1 if the digit (row) belongs to the concept (column).
    truth = np.array(
        [[int(digit in concept_to_class[name]) for name in concept_names] for digit in digits]
    )

    if not save_dir.exists():
        os.makedirs(save_dir)

    # [MOD] Model, data and concept sets come from the task helpers of this file; the model
    # is loaded exactly as in global_explanations.
    # [ORIG] model_dir = model_dir / model_name
    # [ORIG] model = ClassifierMnist(latent_dim, model_name)
    # [ORIG] model.load_state_dict(torch.load(model_dir / f"{model_name}.pt"), strict=False)
    # [ORIG] model.to(device)
    # [ORIG] model.eval()
    train_data, _val_data, test_data = _load_mnist_data(task_args, data_dir)
    test_loader = DataLoader(test_data, batch_size)
    model = _load_mnist_concept_model(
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
    qnet = model.model  # the classifier that is attacked

    test_loss, test_acc = qnet.test_epoch(device, test_loader)
    logging.info(f"Circuit {circuit_idx}: test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")

    # [MOD] Basis of the linear probes (O_C) and of the QCI. pullback: the per-concept basis
    # selected below, shared with the RBF CAR. random: the shared random basis of
    # quantum_concept_importance; it is the same Pauli set as the random representation of
    # global_explanations (same seed and size), so both probes then use the same coordinates.
    # If the two sets ever differ, the linear probes get their own wrapper on the same QNet.
    oc_model = model
    shared_random_idx = None
    if repr_mode == "random":
        shared_random_idx, shared_random_names = _select_top_observable_indices(
            model,
            train_data[0][0].unsqueeze(0).numpy(),
            repr_mode="random",
            random_seed=int(random_seed),
            top_n=top_n,
            target_mode="z_sum",
            aggregate="mean_abs",
        )
        shared_random_idx = np.asarray(shared_random_idx, dtype=np.int64)
        logging.info(f"Shared random observables for all concepts: {shared_random_names}")
        if not np.array_equal(shared_random_idx, model._observable_indices_for_repr("random")):
            logging.info("Random bases of the RBF and linear probes differ; using one wrapper each.")
            oc_model = TaskConceptModelWrapper(
                qnet,
                repr_mode="pullback",
                random_seed=random_seed,
                pullback_target_mode="z_sum",
                concept_layer=task_args.concept_layer,
            )
            oc_model.set_pullback_observables(shared_random_idx)

    # Fit the concept classifiers for each concept, once, on clean training images.
    results_data = []
    car_classifiers = [CAR(device, batch_size) for _ in concept_names]
    # [MOD] The CAV / TCAV column is replaced by O_C: TCAV needs gradients with respect to the
    # representation. O_C uses a linear CAR, as in quantum_concept_importance.
    # [ORIG] cav_classifiers = [CAV(device) for _ in concept_to_class]
    oc_classifiers = [CAR(device, batch_size, kernel="linear") for _ in concept_names]
    concept_pullback_indices: list = [None for _ in concept_names]
    for concept_id, concept_name in enumerate(concept_names):
        logging.info(f"Now fitting concept classifiers for {concept_name}")
        X_train, C_train = generate_mnist_digits_concept_dataset(
            train_data, concept_to_class[concept_name], task_args.concept_set_size, random_seed
        )
        if repr_mode == "pullback":
            # [MOD] Concept basis as in global_explanations (top-n Paulis of the pulled-back readout).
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
        # [ORIG] cav_classifier.fit(H_train, y_train)
        if oc_model is not model:
            H_train = oc_model.input_to_representation(X_train).detach().cpu().numpy()
        oc_classifiers[concept_id].fit(H_train, C_train.numpy())
    # Coefficients w of O_C = sum_j w_j P_j and the Pauli indices they refer to (for the QCI).
    concept_observable_coeffs = [
        np.asarray(oc.classifier.coef_, dtype=np.float32).reshape(-1) for oc in oc_classifiers
    ]
    qci_indices = (
        concept_pullback_indices
        if repr_mode == "pullback"
        else [shared_random_idx] * len(concept_names)
    )

    def _concept_coordinates(X: torch.Tensor) -> tuple[list, list]:
        """Concept coordinates Phi_C(x) of a batch, one array per concept, for the RBF CARs
        and for the linear CARs (the same arrays whenever both probes share a basis)."""
        if repr_mode == "pullback":
            H_car = []
            for selected_idx in concept_pullback_indices:
                model.set_pullback_observables(selected_idx)
                H_car.append(model.input_to_representation(X).detach().cpu().numpy())
            return H_car, H_car
        H = model.input_to_representation(X).detach().cpu().numpy()
        H_oc = H if oc_model is model else oc_model.input_to_representation(X).detach().cpu().numpy()
        return [H] * len(concept_names), [H_oc] * len(concept_names)

    # [MOD] Adam step size eps / n_steps (= 1e-3, Adam's default, for eps=0.1 and 100 steps), so
    # that the perturbation can reach larger bounds within the same number of steps.
    # [ORIG] attacker = Attacker(model, 100, 0.1, device)
    attacker = Attacker(qnet, n_steps, eps, device, lr=eps / n_steps)

    # [MOD] Attack the whole test set once and reuse the adversarial images for every
    # proportion (CARs re-attacks the first images of each batch for every proportion).
    # The target is the output distribution on the clean image, as in the paper
    # (CrossEntropy[f(x), f(x + eps)]); QNet returns log-probabilities, hence exp().
    logging.info(f"Now attacking the test set (eps={eps:g}, {n_steps} steps)")
    adv_batches, clean_pred_batches = [], []
    max_perturbation, adv_min, adv_max = 0.0, 1.0, 0.0
    for X_test, _ in tqdm(test_loader, unit="batch", leave=False):
        X_test = X_test.to(device)
        with torch.no_grad():
            clean_prob = qnet(X_test).exp()
        X_adv = attacker.make_adversarial_example(X_test, clean_prob)
        max_perturbation = max(max_perturbation, float((X_adv - X_test).abs().max()))
        adv_min, adv_max = min(adv_min, float(X_adv.min())), max(adv_max, float(X_adv.max()))
        adv_batches.append(X_adv.cpu())
        clean_pred_batches.append(clean_prob.argmax(dim=-1).cpu())
    logging.info(
        f"Circuit {circuit_idx}: max|x_adv - x| = {max_perturbation:.6f} (bound {eps:g}), "
        f"adversarial pixel range = [{adv_min:.3f}, {adv_max:.3f}]"
    )

    logging.info("Now predicting concepts on the test set")
    summary_data = []
    per_image = {}  # [MOD] per-image predictions for every proportion (stability table)
    for attack_prop in task_args.adv_proportions:
        logging.info(f"Working with {100*attack_prop}% of adversarial samples")
        correct, changed = [], []
        pred_all, tcar_all, sc_all = [], [], []
        alpha_scores = {concept_name: [] for concept_name in concept_names}
        for batch_id, (X_test, y_test) in enumerate(tqdm(test_loader, unit="batch", leave=False)):
            n_attacks = int(len(X_test) * attack_prop)
            X_test = X_test.to(device)
            X_adv, X_test = torch.split(X_test, [n_attacks, len(X_test) - n_attacks])
            if n_attacks > 0:
                # [MOD] Take the adversarial versions computed above for the same images.
                # [ORIG] X_adv = attacker.make_adversarial_example(X_adv, model(X_adv))
                X_adv = adv_batches[batch_id][:n_attacks].to(device)
            X_test = torch.cat([X_adv, X_test])

            # [MOD] Accuracy and share of predictions changed by the attack on this mixed set.
            with torch.no_grad():
                pred = qnet(X_test).argmax(dim=-1).cpu()
            correct.append((pred == y_test).numpy())
            changed.append((pred != clean_pred_batches[batch_id]).numpy())

            # [MOD] One set of concept coordinates per concept instead of one shared H_test.
            # [ORIG] H_test = (
            # [ORIG]     model.input_to_representation(X_test.to(device)).detach().cpu().numpy()
            # [ORIG] )
            # [ORIG] car_preds = [car.predict(H_test) for car in car_classifiers]
            H_car, H_oc = _concept_coordinates(X_test)
            car_preds = [car.predict(H) for car, H in zip(car_classifiers, H_car)]
            # [MOD] In place of TCAV: s_C(x) = w . Phi_C(x) + b, the decision function of the
            # linear CAR, i.e. Tr(rho(x) O_C) plus the SVM intercept.
            # [ORIG] cav_preds = [
            # [ORIG]     cav.concept_importance(
            # [ORIG]         H_test, y_test, 10, model.representation_to_output
            # [ORIG]     )
            # [ORIG]     for cav in cav_classifiers
            # [ORIG] ]
            oc_scores = [oc.classifier.decision_function(H) for oc, H in zip(oc_classifiers, H_oc)]

            # [MOD] Per-image QCI of every class, computed as in quantum_concept_importance.
            eff_coeff_full, _ = _compute_head_pullback_coefficients_per_class(
                model,
                X_test.cpu().numpy().astype(np.float32, copy=False),
            )  # [batch, n_classes, n_observables]
            for concept_id, concept_name in enumerate(concept_names):
                o_eff = eff_coeff_full[:, :, qci_indices[concept_id]]
                o_c = concept_observable_coeffs[concept_id]
                denom = np.linalg.norm(o_eff, axis=2) * max(np.linalg.norm(o_c), 1e-12)
                denom = np.maximum(denom, 1e-12)
                alpha = np.einsum("bki,i->bk", o_eff, o_c) / denom
                alpha_scores[concept_name].append(alpha.astype(np.float32, copy=False))

            pred_all.append(pred.numpy())
            tcar_all.append(np.stack(car_preds, axis=1).astype(int))
            sc_all.append(np.stack(oc_scores, axis=1))

            # [MOD] Class = digit of the image (its true label), as in global_explanations.
            labels = [digits[int(label)] for label in y_test]
            targets = [
                [int(label in concept_to_class[concept]) for label in labels]
                for concept in concept_to_class
            ]

            results_data += [
                [attack_prop * 100, "TCAR", label]
                + [int(car_pred[idx]) for car_pred in car_preds]
                for idx, label in enumerate(labels)
            ]
            # [MOD] O_C rows (sign of s_C) take the place of the TCAV rows.
            # [ORIG] results_data += [
            # [ORIG]     [attack_prop * 100, "TCAV", label.item()]
            # [ORIG]     + [int(cav_pred[idx] > 0) for cav_pred in cav_preds]
            # [ORIG]     for idx, label in enumerate(y_test)
            # [ORIG] ]
            results_data += [
                [attack_prop * 100, "O_C", label]
                + [int(oc_score[idx] > 0) for oc_score in oc_scores]
                for idx, label in enumerate(labels)
            ]
            results_data += [
                [attack_prop * 100, "True Prop.", label]
                + [target[idx] for target in targets]
                for idx, label in enumerate(labels)
            ]
        # [MOD] Class x concept QCI matrix on this mixed test set and its correlation with the
        # ground truth, as in quantum_concept_importance.
        qci_matrix = np.stack(
            [np.concatenate(alpha_scores[name], axis=0).mean(axis=0) for name in concept_names],
            axis=1,
        )
        summary_data.append(
            {
                "adv_pct": attack_prop * 100,
                "accuracy": float(np.concatenate(correct).mean()),
                "pred_changed": float(np.concatenate(changed).mean()),
                "corr_qci": float(np.corrcoef(qci_matrix.ravel(), truth.ravel())[0, 1]),
            }
        )
        per_image[attack_prop] = {
            "pred": np.concatenate(pred_all),
            "tcar": np.concatenate(tcar_all),
            "sc": np.concatenate(sc_all),
            "qci": pd.DataFrame(qci_matrix, index=pd.Index(digits, name="Class"), columns=concept_names),
        }

    logging.info(f"Saving results in {save_dir}")
    csv_path = save_dir / "metrics.csv"
    results_df = pd.DataFrame(
        results_data,
        columns=["Adversarial %", "Method", "Class"] + list(concept_to_class.keys()),
    )
    results_df.to_csv(csv_path, index=False)
    scores_data = []
    classes = results_df["Class"].unique()
    methods = results_df["Method"].unique()
    adv_pcts = results_df["Adversarial %"].unique()
    concepts = concept_to_class.keys()
    for adv_pct, class_idx, concept, method in itertools.product(
        adv_pcts, classes, concepts, methods
    ):
        attr = np.array(
            results_df.loc[
                (results_df.Class == class_idx)
                & (results_df.Method == method)
                & (results_df["Adversarial %"] == adv_pct)
            ][concept]
        )
        # [MOD] float() only makes the type explicit; the value is the same.
        # [ORIG] score = np.sum(attr) / len(attr)
        score = float(np.sum(attr)) / len(attr)
        scores_data.append([adv_pct, method, class_idx, concept, score])
    scores_df = pd.DataFrame(
        scores_data, columns=["Adversarial %", "Method", "Class", "Concept", "Score"]
    )
    corr_data = []
    for adv_pct in adv_pcts:
        tcar_scores = scores_df.loc[
            (scores_df.Method == "TCAR") & (scores_df["Adversarial %"] == adv_pct)
        ]["Score"]
        true_scores = scores_df.loc[
            (scores_df.Method == "True Prop.") & (scores_df["Adversarial %"] == adv_pct)
        ]["Score"]
        corr_data.append([adv_pct, "TCAR", np.corrcoef(tcar_scores, true_scores)[0, 1]])
        # [MOD] Same correlation for the O_C scores (share of images with s_C > 0).
        oc_class_scores = scores_df.loc[
            (scores_df.Method == "O_C") & (scores_df["Adversarial %"] == adv_pct)
        ]["Score"]
        corr_data.append([adv_pct, "O_C", np.corrcoef(oc_class_scores, true_scores)[0, 1]])
    # [MOD] QCI correlations (computed above) are shown in the same table.
    corr_data += [[row["adv_pct"], "QCI", row["corr_qci"]] for row in summary_data]
    corr_df = pd.DataFrame(
        corr_data, columns=["Adversarial %", "Method", "Correlation"]
    )
    results_md = pd.pivot_table(
        data=corr_df,
        index="Adversarial %",
        columns="Method",
        aggfunc="mean",
        values="Correlation",
    ).to_markdown()
    # [MOD] Log the table on its own lines.
    # [ORIG] logging.info(results_md)
    logging.info(f"Circuit {circuit_idx}: correlation with True Prop.\n{results_md}")

    # [MOD] Everything below is added to the CARs experiment (which returns nothing).
    # One summary row per adversarial proportion.
    summary_df = pd.DataFrame(summary_data)
    corr_table = corr_df.pivot(index="Adversarial %", columns="Method", values="Correlation")
    summary_df["corr_tcar"] = corr_table["TCAR"].reindex(summary_df["adv_pct"]).to_numpy()
    summary_df["corr_oc"] = corr_table["O_C"].reindex(summary_df["adv_pct"]).to_numpy()
    summary_df = summary_df[
        ["adv_pct", "accuracy", "pred_changed", "corr_tcar", "corr_oc", "corr_qci"]
    ]
    logging.info(
        f"Circuit {circuit_idx}: adversarial robustness summary\n{summary_df.to_markdown(index=False)}"
    )

    # Per-image stability: every test image, clean version (0%) against adversarial version (100%).
    def _rate(values: np.ndarray) -> float:
        return float(np.mean(values)) if len(values) else float("nan")

    clean, adv = per_image[0], per_image[1]
    true_member = truth[test_data.Y.numpy()]  # [n_images, n_concepts], concepts of the true digit
    pred_member = truth[adv["pred"]]  # concepts of the digit predicted on the adversarial image
    flipped = adv["pred"] != clean["pred"]  # prediction changed by the attack
    stability_data = []
    for concept_id, concept_name in enumerate(concept_names):
        sc_clean, sc_adv = clean["sc"][:, concept_id], adv["sc"][:, concept_id]
        tcar_clean, tcar_adv = clean["tcar"][:, concept_id], adv["tcar"][:, concept_id]
        oc_clean, oc_adv = (sc_clean > 0).astype(int), (sc_adv > 0).astype(int)
        member, new_member = true_member[:, concept_id], pred_member[:, concept_id]
        # Flipped images whose true digit and newly predicted digit disagree on this concept.
        follow = flipped & (member != new_member)
        stability_data.append(
            {
                "concept": concept_name,
                # Mean |s_C(x_adv) - s_C(x)| in units of the std of s_C over clean test images.
                "sc_shift": float(np.mean(np.abs(sc_adv - sc_clean)) / max(np.std(sc_clean), 1e-12)),
                "sc_sign_flip": _rate(oc_adv != oc_clean),
                "tcar_flip": _rate(tcar_adv != tcar_clean),
                "n_flipped": int(flipped.sum()),
                "n_follow": int(follow.sum()),
                # On the `follow` images: share whose explanation agrees with the new prediction.
                "tcar_follow_pred": _rate(tcar_adv[follow] == new_member[follow]),
                "oc_follow_pred": _rate(oc_adv[follow] == new_member[follow]),
                # On images whose prediction is unchanged: agreement with the ground truth.
                "tcar_agree_unflipped": _rate(tcar_adv[~flipped] == member[~flipped]),
                "oc_agree_unflipped": _rate(oc_adv[~flipped] == member[~flipped]),
                # Reference: agreement with the ground truth on all clean images.
                "tcar_agree_clean": _rate(tcar_clean == member),
                "oc_agree_clean": _rate(oc_clean == member),
            }
        )
    stability_df = pd.DataFrame(stability_data)
    logging.info(
        f"Circuit {circuit_idx}: clean vs. adversarial image, per concept\n"
        f"{stability_df.to_markdown(index=False)}"
    )
    return {
        "summary": summary_df,
        "stability": stability_df,
        "scores": scores_df,
        "qci": {attack_prop: values["qci"] for attack_prop, values in per_image.items()},
    }


def aggregate_adversarial_robustness(circuits, model_root: Path, args, task_args, weight_root: Path):
    """Run the adversarial robustness experiment for every circuit and save the two aggregate CSVs."""
    adv_eps = getattr(args, "adv_eps", None)
    eps = float(task_args.adv_eps if adv_eps is None else adv_eps)
    summaries, stabilities = [], []
    for circuit_idx, (single, enta) in enumerate(circuits, start=1):
        arch_code = [task_args.n_qubits, task_args.n_layers]
        design = single_enta_to_design(single, enta, arch_code)
        model_name = f"model_{args.latent_dim}_circuit_{circuit_idx}"

        logging.info(
            f"Running adversarial robustness for circuit {circuit_idx}/{len(circuits)} with model {model_name}"
        )
        stats = adversarial_robustness(
            task_args,
            circuit_idx,
            args.seed,
            args.batch_size,
            model_name=model_name,
            design=design,
            shuffle=args.shuffle,
            repr_mode=args.repr,
            save_dir=model_root / "adversarial_robustness" / f"circuit_{circuit_idx}",
            weight_dir=weight_root,
            adv_eps=eps,
        )
        # One row per (circuit, adversarial proportion) and per (circuit, concept).
        for key, frames in (("summary", summaries), ("stability", stabilities)):
            frame = stats[key].copy()
            frame.insert(0, "circuit", circuit_idx)
            frames.append(frame)

    if not summaries:
        return pd.DataFrame(), pd.DataFrame()
    # The bound is part of the file names, so runs with different --adv_eps do not overwrite
    # each other.
    suffix = f"{args.repr}_seed_{args.seed}_shuffle_{args.shuffle}_eps_{eps:g}"
    summary_df = pd.concat(summaries, ignore_index=True)
    stability_df = pd.concat(stabilities, ignore_index=True)
    summary_df.to_csv(model_root / f"adv_all_circuits_{suffix}.csv", index=False)
    stability_df.to_csv(model_root / f"adv_stability_all_circuits_{suffix}.csv", index=False)
    return summary_df, stability_df
# [MOD END]


def train_circuit(circuits, args, task_args, weight_root: Path):
    for circuit_idx, (single, enta) in enumerate(circuits, start=1):
        arch_code = [task_args.n_qubits, task_args.n_layers]
        design = single_enta_to_design(single, enta, arch_code)

        model_name = f"model_{args.latent_dim}_circuit_{circuit_idx}"

        # [MOD] Log the task that is actually run instead of a fixed "MNIST8".
        # [ORIG] logging.info(
        # [ORIG]     f"Running MNIST8 experiment {circuit_idx}/{len(circuits)} with model {model_name}"
        # [ORIG] )
        logging.info(
            f"Running {task_args.task} training for circuit {circuit_idx}/{len(circuits)} with model {model_name}"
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
                save_dir=model_root / "global_explanations" / f"{task_args.task.lower()}_global_{circuit_idx}",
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser()
    # [MOD] MNIST10 is the default; task presets also support the MNIST8 comparison.
    parser.add_argument("--task", type=str, choices=["mnist10", "mnist8"], default="mnist10")
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--latent_dim", type=int, default=50)
    parser.add_argument("--repr", type=str, default="pullback", choices=["pullback", "random"])
    parser.add_argument("--train", action="store_true", default=False)
    parser.add_argument("--shuffle", action="store_true", default=False)
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument(
        "--name",
        type=str,
        default="explanations",
        choices=["explanations", "adversarial_robustness"],
    )
    parser.add_argument("--adv_eps", type=float, default=None)
    args = parser.parse_args()

    task_args = Arguments(task=args.task.upper(), fold=1)
    if args.batch_size is None:
        args.batch_size = task_args.batch_size
    circuit_dir, weight_root, result_root = _task_paths(task_args)
    result_root.mkdir(parents=True, exist_ok=True)
    circuits = load_or_generate_circuits(
        circuit_dir / "random_circuits.json",
        task_args.n_qubits,
        task_args.n_layers,
        task_args.n_circuits,
    )[:task_args.n_circuits_used]

    if args.train:
        train_circuit(circuits, args, task_args, weight_root)

    # [MOD] Keep global explanations and QCI as the default; adversarial is selectable by name.
    # [ORIG] aggregate_global_explanations(circuits, RESULT_ROOT, args, mnist8_args, WEIGHT_ROOT)
    # [ORIG] aggregate_quantum_concept_importance(circuits, RESULT_ROOT, args, mnist8_args, WEIGHT_ROOT)
    if args.name == "explanations":
        aggregate_global_explanations(circuits, result_root, args, task_args, weight_root)
        aggregate_quantum_concept_importance(circuits, result_root, args, task_args, weight_root)
    else:
        aggregate_adversarial_robustness(circuits, result_root, args, task_args, weight_root)
