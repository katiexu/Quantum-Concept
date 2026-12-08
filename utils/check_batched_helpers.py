"""[MOD] Consistency check: batched (fast) helpers vs. the original per-sample dense code.

Run from the repository root:

    python3 -m utils.check_batched_helpers

For each task (SEER: 6 qubits, MNIST8: 8 qubits) it builds an untrained QNet on a random
circuit and compares, on random inputs,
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
from models.FusionModel import QNet, single_enta_to_design
from utils.quantum_circuit_helpers import (
    TaskConceptModelWrapper,
    _build_xyz_zz_observables,
    _compute_head_pullback_coefficients_per_class,
    _compute_pullback_coefficients_over_set,
    build_target_observable,
    generate_random_circuits,
    state_to_selected_observable_features_torch,
)

TOLERANCE = 1e-5


def _reference_coefficients(wrapper, x_proc: torch.Tensor, target_obs: np.ndarray) -> np.ndarray:
    """Original per-sample loop of _compute_pullback_coefficients_over_set."""
    family, _ = _build_xyz_zz_observables(wrapper.args.n_qubits)
    rows = []
    for idx in range(x_proc.shape[0]):
        u_tail = wrapper._build_remaining_unitary(x_proc[idx].detach().cpu().numpy())
        o_pullback = u_tail.conj().T @ target_obs @ u_tail
        rows.append(
            [
                float(np.real(np.trace(op.conj().T @ o_pullback)))
                / float(np.real(np.trace(op.conj().T @ op)))
                for op in family
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _reference_features(wrapper, x_proc: torch.Tensor, indices: np.ndarray) -> np.ndarray:
    """Original _get_statevector + dense expectation values."""
    family, _ = _build_xyz_zz_observables(wrapper.args.n_qubits)
    dim = 1 << wrapper.args.n_qubits
    zero_state = np.zeros(dim, dtype=np.complex64)
    zero_state[0] = 1.0
    states = np.stack(
        [
            wrapper._build_full_unitary(x_proc[idx].detach().cpu().numpy()) @ zero_state
            for idx in range(x_proc.shape[0])
        ]
    )
    observables = torch.tensor(np.stack([family[int(i)] for i in indices]), dtype=torch.complex64)
    return state_to_selected_observable_features_torch(torch.from_numpy(states), observables).numpy()


def check_task(task: str, device: torch.device, n_samples: int = 6) -> float:
    task_args = Arguments(task=task)
    random.seed(0)
    torch.manual_seed(0)
    single, enta = generate_random_circuits(task_args.n_qubits, task_args.n_layers, 2)[0]
    design = single_enta_to_design(single, enta, [task_args.n_qubits, task_args.n_layers])
    wrapper = TaskConceptModelWrapper(
        QNet(task_args, design).to(device).eval(),
        repr_mode="pullback",
        pullback_target_mode="z_sum",
        concept_layer=task_args.concept_layer,
    )

    x = torch.randn(n_samples, task_args.input_dim)
    x_np = x.numpy()
    x_proc = wrapper.preprocess(x)
    n_qubits = task_args.n_qubits
    indices = np.random.default_rng(0).choice(
        len(_build_xyz_zz_observables(n_qubits)[0]), size=task_args.pullback_top_n, replace=False
    )
    wrapper.set_pullback_observables(indices)

    diffs = {}
    for mode in ("z_sum", "head_absorbed"):
        fast, _ = _compute_pullback_coefficients_over_set(wrapper, x_np, target_mode=mode)
        target = build_target_observable(n_qubits, mode=mode, model=wrapper)
        diffs[f"pullback[{mode}]"] = np.abs(fast - _reference_coefficients(wrapper, x_proc, target)).max()

    per_class, _ = _compute_head_pullback_coefficients_per_class(wrapper, x_np)
    for class_idx in range(per_class.shape[1]):
        target = build_target_observable(
            n_qubits, mode="head_absorbed", model=wrapper, target_label=class_idx
        )
        diff = np.abs(per_class[:, class_idx] - _reference_coefficients(wrapper, x_proc, target)).max()
        diffs["pullback[per-class head]"] = max(diffs.get("pullback[per-class head]", 0.0), diff)

    fast_feat = wrapper.input_to_representation(x).cpu().numpy()
    diffs["concept coordinates"] = np.abs(fast_feat - _reference_features(wrapper, x_proc, indices)).max()

    for name, diff in diffs.items():
        print(f"  {task:<7} {str(device):<5} {name:<26} max abs diff = {diff:.2e}")
    return float(max(diffs.values()))


if __name__ == "__main__":
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    worst = max(check_task(task, device) for task in ("SEER", "MNIST8") for device in devices)
    if worst > TOLERANCE:
        print(f"FAILED: max abs diff {worst:.2e} exceeds {TOLERANCE:.0e}")
        sys.exit(1)
    print(f"OK: batched helpers match the reference implementation (max abs diff {worst:.2e}).")
