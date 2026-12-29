"""MNIST10 experiment runner for the classical MLP comparison."""

import argparse
import logging
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from Arguments import Arguments
from explanations.concept import CAR
from models.MLPModel import MLPNet
from mnist_tq import DATA_DIR, _load_mnist_data
from utils.dataset import generate_mnist_digits_concept_dataset
from utils.robustness import Attacker
from utils.quantum_circuit_helpers_new import resolve_device


def _roots(task_args) -> tuple[Path, Path]:
    shape = f"w{task_args.mlp_width}_l{task_args.mlp_layers}"
    task_name = task_args.task.lower()
    return (
        Path.cwd() / "models" / "weights" / f"{task_name}_mlp" / shape,
        Path.cwd() / "results" / f"{task_name}_mlp" / shape,
    )


def _model_name(seed: int) -> str:
    return f"model_seed_{seed}"


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def train_model(
    task_args,
    random_seed: int,
    batch_size: int,
    model_dir: Path | None = None,
    data_dir: Path = DATA_DIR,
) -> Path:
    # [MOD] Train one MLP checkpoint per seed, selecting it on the validation split as for VQC.
    weight_root, _ = _roots(task_args)
    weight_root = Path(model_dir) if model_dir is not None else weight_root
    model_dir = weight_root / _model_name(random_seed)
    weight_path = model_dir / "mlp_model.pt"
    if weight_path.exists():
        logging.info("MLP weights already exist at %s; skipping training.", weight_path)
        return weight_path

    _set_seed(random_seed)
    device = resolve_device(task_args.device)
    train_data, val_data, test_data = _load_mnist_data(task_args, data_dir)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    weight_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{model_dir.name}_in_progress_", dir=weight_root))
    try:
        model = MLPNet(task_args)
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
        if model_dir.exists():
            raise FileExistsError(f"MLP weights appeared while training: {model_dir}")
        tmp_dir.rename(model_dir)
        logging.info("MLP training finished; weights saved in %s", model_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return weight_path


def _load_model(task_args, random_seed: int, shuffle: bool, device: torch.device) -> MLPNet:
    _set_seed(random_seed)
    model = MLPNet(task_args)
    if shuffle:
        logging.info("Using a randomly initialized (untrained) MLP.")
    else:
        weight_root, _ = _roots(task_args)
        weight_path = weight_root / _model_name(random_seed) / "mlp_model.pt"
        if not weight_path.exists():
            raise FileNotFoundError(f"MLP checkpoint not found: {weight_path}; train the MLP first.")
        model.load_state_dict(torch.load(weight_path, map_location=device), strict=True)
    model.to(device)
    model.eval()
    return model


def _represent(model: MLPNet, images: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        values = model.input_to_representation(images.to(device))
    return values.detach().cpu().numpy()


def _fit_classifiers(task_args, train_data, model: MLPNet, device, batch_size, seed):
    names = list(task_args.concept_to_class)
    classifiers = {"TCAR": [], "O_C": []}
    for name in names:
        images, labels = generate_mnist_digits_concept_dataset(
            train_data, task_args.concept_to_class[name], task_args.concept_set_size, seed
        )
        representations = _represent(model, images, device)
        for method, kernel in (("TCAR", "rbf"), ("O_C", "linear")):
            classifier = CAR(device, batch_size, kernel=kernel)
            classifier.fit(representations, labels.numpy())
            classifiers[method].append(classifier)
    return classifiers


def _truth_matrix(task_args) -> np.ndarray:
    return np.asarray(
        [
            [int(digit in task_args.concept_to_class[name]) for name in task_args.concept_to_class]
            for digit in task_args.digits_of_interest
        ],
        dtype=np.int64,
    )


def _score_frame(task_args, digits, predictions, method: str) -> pd.DataFrame:
    names = list(task_args.concept_to_class)
    truth = _truth_matrix(task_args)
    rows = []
    for digit_idx, digit in enumerate(task_args.digits_of_interest):
        mask = np.asarray(digits) == digit
        rows.append([digit] + predictions[mask].mean(axis=0).tolist())
    matrix = np.asarray([row[1:] for row in rows], dtype=float)
    correlation = float(np.corrcoef(matrix.ravel(), truth.ravel())[0, 1])
    return pd.DataFrame(
        [row + [correlation] for row in rows],
        columns=["class"] + names + ["corr_with_truth"],
    )


def _collect_test_predictions(model, classifiers, test_data, task_args, device, batch_size):
    loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    digits, labels, representations = [], [], []
    with torch.no_grad():
        for images, target in loader:
            digits.extend(task_args.digits_of_interest[int(index)] for index in target.tolist())
            labels.append(target.numpy())
            representations.append(_represent(model, images, device))
    all_representations = np.concatenate(representations)
    concept_predictions = {
        method: np.column_stack(
            [classifier.predict(all_representations) for classifier in classifiers[method]]
        ).astype(np.int64)
        for method in ("TCAR", "O_C")
    }
    return np.asarray(digits), np.concatenate(labels), concept_predictions


def global_explanations(
    task_args,
    random_seed: int,
    batch_size: int,
    shuffle: bool,
    data_dir: Path = DATA_DIR,
    save_dir: Path | None = None,
):
    # [MOD] Compare RBF region membership and a linear concept probe on the MLP hidden activation.
    _set_seed(random_seed)
    device = resolve_device(task_args.device)
    train_data, _val_data, test_data = _load_mnist_data(task_args, data_dir)
    model = _load_model(task_args, random_seed, shuffle, device)
    test_acc = model.test_epoch(device, DataLoader(test_data, batch_size=batch_size))[1]
    logging.info("MLP test accuracy: %.4f", test_acc)
    classifiers = _fit_classifiers(task_args, train_data, model, device, batch_size, random_seed)
    digits, _labels, predictions = _collect_test_predictions(
        model, classifiers, test_data, task_args, device, batch_size
    )

    output_root = Path(save_dir) if save_dir is not None else _roots(task_args)[1]
    output_root.mkdir(parents=True, exist_ok=True)
    outputs = {}
    suffix = f"seed_{random_seed}_shuffle_{shuffle}"
    for method, prefix in (("TCAR", "tcar"), ("O_C", "linear")):
        frame = _score_frame(task_args, digits, predictions[method], method)
        path = output_root / f"{prefix}_{suffix}.csv"
        frame.to_csv(path, index=False)
        outputs[method] = frame
        logging.info("%s correlation with concept truth: %.4f", method, frame["corr_with_truth"].iloc[0])
    return outputs


def adversarial_robustness(
    task_args,
    random_seed: int,
    batch_size: int,
    shuffle: bool,
    adv_eps: float,
    data_dir: Path = DATA_DIR,
    save_dir: Path | None = None,
):
    # [MOD] Reuse the VQC attack objective and compare region membership / linear probe without QCI.
    _set_seed(random_seed)
    device = resolve_device(task_args.device)
    train_data, _val_data, test_data = _load_mnist_data(task_args, data_dir)
    model = _load_model(task_args, random_seed, shuffle, device)
    classifiers = _fit_classifiers(task_args, train_data, model, device, batch_size, random_seed)
    loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    attacker = Attacker(model, task_args.adv_n_steps, adv_eps, device, lr=adv_eps / task_args.adv_n_steps)

    adv_batches, clean_predictions = [], []
    maximum_perturbation = 0.0
    for images, _labels in tqdm(loader, desc=f"MLP attack eps={adv_eps:g}", unit="batch", leave=False):
        images = images.to(device)
        with torch.no_grad():
            clean_probabilities = model(images).exp()
        adversarial = attacker.make_adversarial_example(images, clean_probabilities)
        maximum_perturbation = max(
            maximum_perturbation, float((adversarial - images).abs().max().detach().cpu())
        )
        adv_batches.append(adversarial.cpu())
        clean_predictions.append(clean_probabilities.argmax(dim=-1).cpu().numpy())
    logging.info("Maximum pixel perturbation %.6f (bound %.3f)", maximum_perturbation, adv_eps)

    # Keep per-image values so the aggregate correlations and stability table are reproducible.
    names = list(task_args.concept_to_class)
    truth = _truth_matrix(task_args)
    summary_rows, stability_rows, metric_frames = [], [], {}
    for proportion in task_args.adv_proportions:
        digit_parts, pred_parts, changed_parts = [], [], []
        concept_parts = {"TCAR": [], "O_C": []}
        true_parts = []
        for batch_id, (images, target) in enumerate(loader):
            n_attacks = int(len(images) * proportion)
            mixed = images.clone()
            if n_attacks:
                mixed[:n_attacks] = adv_batches[batch_id][:n_attacks]
            mixed = mixed.to(device)
            with torch.no_grad():
                predictions = model(mixed).argmax(dim=-1).cpu().numpy()
                hidden = model.input_to_representation(mixed).cpu().numpy()
            digits = np.asarray(
                [task_args.digits_of_interest[int(index)] for index in target.tolist()], dtype=np.int64
            )
            clean_pred = clean_predictions[batch_id]
            digit_parts.append(digits)
            pred_parts.append(predictions)
            changed_parts.append(predictions != clean_pred)
            true_parts.append(truth[target.numpy()])
            for method in ("TCAR", "O_C"):
                concept_parts[method].append(
                    np.column_stack(
                        [classifier.predict(hidden) for classifier in classifiers[method]]
                    ).astype(np.int64)
                )
        digits = np.concatenate(digit_parts)
        predicted = np.concatenate(pred_parts)
        changed = np.concatenate(changed_parts)
        true_membership = np.concatenate(true_parts)
        concept_predictions = {key: np.concatenate(value) for key, value in concept_parts.items()}
        scores = {
            method: _score_frame(task_args, digits, concept_predictions[method], method)
            for method in ("TCAR", "O_C")
        }
        accuracy = float(np.mean(predicted == test_data.targets.numpy()))
        summary_rows.append(
            {
                "adv_pct": float(proportion * 100),
                "accuracy": accuracy,
                "pred_changed": float(changed.mean()),
                "corr_tcar": float(scores["TCAR"]["corr_with_truth"].iloc[0]),
                "corr_oc": float(scores["O_C"]["corr_with_truth"].iloc[0]),
            }
        )
        metric_frame = pd.DataFrame(
            {
                "adv_pct": proportion * 100,
                "true_digit": digits,
                "clean_prediction": np.concatenate(clean_predictions),
                "prediction": predicted,
                "correct": predicted == test_data.targets.numpy(),
                "prediction_changed": changed,
            }
        )
        for concept_id, name in enumerate(names):
            metric_frame[f"true_{name}"] = true_membership[:, concept_id]
            metric_frame[f"TCAR_{name}"] = concept_predictions["TCAR"][:, concept_id]
            metric_frame[f"O_C_{name}"] = concept_predictions["O_C"][:, concept_id]
        metric_frames[proportion] = metric_frame

    clean = metric_frames[0]
    adversarial = metric_frames[1]
    flipped = adversarial["prediction_changed"].to_numpy(dtype=bool)
    for name in names:
        clean_tcar = clean[f"TCAR_{name}"].to_numpy()
        adv_tcar = adversarial[f"TCAR_{name}"].to_numpy()
        clean_oc = clean[f"O_C_{name}"].to_numpy()
        adv_oc = adversarial[f"O_C_{name}"].to_numpy()
        true_member = clean[f"true_{name}"].to_numpy()
        stability_rows.append(
            {
                "concept": name,
                "n_flipped": int(flipped.sum()),
                "tcar_flip": float(np.mean(adv_tcar != clean_tcar)),
                "oc_flip": float(np.mean(adv_oc != clean_oc)),
                "tcar_agree_clean": float(np.mean(clean_tcar == true_member)),
                "oc_agree_clean": float(np.mean(clean_oc == true_member)),
                "tcar_agree_adv": float(np.mean(adv_tcar == true_member)),
                "oc_agree_adv": float(np.mean(adv_oc == true_member)),
            }
        )

    summary = pd.DataFrame(summary_rows)
    stability = pd.DataFrame(stability_rows)
    metrics = pd.concat(metric_frames.values(), ignore_index=True)
    if save_dir is not None:
        output = Path(save_dir)
        output.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(output / "metrics.csv", index=False)
    return {"summary": summary, "stability": stability, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST10 MLP comparison experiments")
    parser.add_argument("--task", default="mnist10")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mlp_width", type=int, default=10)
    parser.add_argument("--mlp_layers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=120)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--name", choices=("explanations", "adversarial_robustness"), default="explanations")
    parser.add_argument("--adv_eps", type=float, default=0.1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    task_args = Arguments(task=args.task, mlp_width=args.mlp_width, mlp_layers=args.mlp_layers)
    weight_root, result_root = _roots(task_args)
    if args.train:
        train_model(task_args, args.seed, args.batch_size, model_dir=weight_root)
        return

    suffix = f"seed_{args.seed}_shuffle_{args.shuffle}"
    if args.name == "explanations":
        global_explanations(task_args, args.seed, args.batch_size, args.shuffle, save_dir=result_root)
    else:
        stats_dir = result_root / "metrics" / f"{suffix}_eps_{args.adv_eps:g}"
        stats = adversarial_robustness(
            task_args,
            args.seed,
            args.batch_size,
            args.shuffle,
            args.adv_eps,
            save_dir=stats_dir,
        )
        stats["summary"].to_csv(result_root / f"adv_{suffix}_eps_{args.adv_eps:g}.csv", index=False)
        stats["stability"].to_csv(
            result_root / f"adv_stability_{suffix}_eps_{args.adv_eps:g}.csv", index=False
        )
        logging.info("Adversarial summary:\n%s", stats["summary"].to_string(index=False))


if __name__ == "__main__":
    main()