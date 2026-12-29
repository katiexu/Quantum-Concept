"""[MOD] Consistency check: batched (fast) helpers vs. the original per-sample dense code.

Run from the repository root:

    python3 -m utils.check_batched_helpers

For each task (SEER, MNIST8, MNIST10) it builds an untrained QNet on a random circuit and compares, on random inputs,
  - pullback coefficients (z_sum and head_absorbed targets),
  - concept coordinates (expectation values at the concept cut),
computed by the batched code and by the reference formulas of the original implementation
(_build_full_unitary / _build_remaining_unitary + dense traces). Needs no data or weights.
"""
import random
import sys

import numpy as np
import torch

from Arguments import Arguments
from models.FusionModel_new import QNet, single_enta_to_design
from utils import quantum_circuit_helpers as original_helpers
from utils.quantum_circuit_helpers_new import (
    TaskConceptModelWrapper,
    _build_sparse_paulis,
    _observable_names,
    _target_diagonal,
    _compute_head_pullback_coefficients_per_class,
    _compute_pullback_coefficients_over_set,
    generate_random_circuits,
)

TOLERANCE = 1e-5


def _reference_wrapper(model, task_args, design):
    """Prepare the original wrapper methods without allocating its dense Pauli cache."""
    wrapper = object.__new__(original_helpers.TaskConceptModelWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = model
    wrapper.args = task_args
    wrapper.design = design
    wrapper.concept_layer = task_args.concept_layer
    wrapper.pullback_target_mode = "z_sum"
    return wrapper


def _reference_coefficients(wrapper, reference, x_proc: torch.Tensor, target_diag: np.ndarray) -> np.ndarray:
    """Original per-sample unitary construction with sparse Pauli trace evaluation."""
    n_qubits = int(wrapper.args.n_qubits)
    pauli_rows, values = _build_sparse_paulis(n_qubits, torch.device("cpu"))
    pauli_rows, values = pauli_rows.numpy(), values.numpy()
    cols = np.arange(1 << n_qubits)
    target_diag = np.asarray(target_diag, dtype=np.float32)
    result_rows = []
    for idx in range(x_proc.shape[0]):
        u_tail = reference._build_remaining_unitary(x_proc[idx].detach().cpu().numpy())
        o_pullback = u_tail.conj().T @ (target_diag[:, None] * u_tail)
        result_rows.append(
            np.real((np.conj(values) * o_pullback[pauli_rows, cols]).sum(axis=1)) / (1 << n_qubits)
        )
    return np.asarray(result_rows, dtype=np.float32)


def _reference_features(wrapper, reference, x_proc: torch.Tensor, indices: np.ndarray) -> np.ndarray:
    """Original full-unitary statevector path with sparse Pauli expectation values."""
    n_qubits = int(wrapper.args.n_qubits)
    dim = 1 << wrapper.args.n_qubits
    zero_state = np.zeros(dim, dtype=np.complex64)
    zero_state[0] = 1.0
    states = np.stack(
        [
            reference._build_full_unitary(x_proc[idx].detach().cpu().numpy()) @ zero_state
            for idx in range(x_proc.shape[0])
        ]
    )
    rows, values = _build_sparse_paulis(n_qubits, torch.device("cpu"))
    rows, values = rows.numpy()[indices], values.numpy()[indices]
    cols = np.arange(dim)
    return np.real((np.conj(states[:, rows]) * values[None, :, :] * states[:, None, :]).sum(axis=-1)).astype(np.float32)


def check_task(task: str, device: torch.device, n_samples: int = 6) -> float:
    task_args = Arguments(task=task)
    random.seed(0)
    torch.manual_seed(0)
    single, enta = generate_random_circuits(task_args.n_qubits, task_args.n_layers, 2)[0]
    design = single_enta_to_design(single, enta, [task_args.n_qubits, task_args.n_layers])
    base_model = QNet(task_args, design).to(device).eval()
    wrapper = TaskConceptModelWrapper(
        base_model,
        repr_mode="pullback",
        pullback_target_mode="z_sum",
        concept_layer=task_args.concept_layer,
    )
    reference = _reference_wrapper(base_model, task_args, design)

    x = torch.randn(n_samples, task_args.input_dim)
    x_np = x.numpy()
    x_proc = wrapper.preprocess(x)
    n_qubits = task_args.n_qubits
    indices = np.random.default_rng(0).choice(
        len(_observable_names(n_qubits)), size=task_args.pullback_top_n, replace=False
    )
    wrapper.set_pullback_observables(indices)

    diffs = {}
    for mode in ("z_sum", "head_absorbed"):
        fast, _ = _compute_pullback_coefficients_over_set(wrapper, x_np, target_mode=mode)
        target = _target_diagonal(wrapper, mode, 0)
        diffs[f"pullback[{mode}]"] = np.abs(fast - _reference_coefficients(wrapper, reference, x_proc, target)).max()

    per_class, _ = _compute_head_pullback_coefficients_per_class(wrapper, x_np)
    for class_idx in range(per_class.shape[1]):
        target = _target_diagonal(wrapper, "head_absorbed", class_idx)
        diff = np.abs(per_class[:, class_idx] - _reference_coefficients(wrapper, reference, x_proc, target)).max()
        diffs["pullback[per-class head]"] = max(diffs.get("pullback[per-class head]", 0.0), diff)

    fast_feat = wrapper.input_to_representation(x).cpu().numpy()
    diffs["concept coordinates"] = np.abs(fast_feat - _reference_features(wrapper, reference, x_proc, indices)).max()

    for name, diff in diffs.items():
        print(f"  {task:<7} {str(device):<5} {name:<26} max abs diff = {diff:.2e}")
    return float(max(diffs.values()))


if __name__ == "__main__":
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    worst = max(check_task(task, device) for task in ("SEER", "MNIST8", "MNIST10") for device in devices)
    if worst > TOLERANCE:
        print(f"FAILED: max abs diff {worst:.2e} exceeds {TOLERANCE:.0e}")
        sys.exit(1)
    print(f"OK: batched helpers match the reference implementation (max abs diff {worst:.2e}).")
