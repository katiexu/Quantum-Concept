"""Task-aware, batched helper overrides; the original helper module stays unchanged."""

import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from utils import quantum_circuit_helpers as _original


def resolve_device(device: str | torch.device) -> torch.device:
    # [MOD] Fall back to CPU when CUDA was requested but is unavailable.
    requested = torch.device(device)
    return requested if requested.type != "cuda" or torch.cuda.is_available() else torch.device("cpu")


def _observable_names(n_qubits: int) -> list[str]:
    names = [f"{axis}{q}" for axis in ("X", "Y", "Z") for q in range(n_qubits)]
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            names.extend((f"X{i}X{j}", f"Y{i}Y{j}", f"Z{i}Z{j}"))
    return names


_SPARSE_PAULI_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _build_sparse_paulis(n_qubits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Store each Pauli string as its one non-zero entry per column."""
    key = (n_qubits, str(device))
    if key in _SPARSE_PAULI_CACHE:
        return _SPARSE_PAULI_CACHE[key]

    terms = []
    for axis in ("X", "Y", "Z"):
        for q in range(n_qubits):
            terms.append(((axis, q),))
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            for axis in ("X", "Y", "Z"):
                terms.append(((axis, i), (axis, j)))

    dim = 1 << n_qubits
    columns = np.arange(dim, dtype=np.int64)
    rows = np.empty((len(terms), dim), dtype=np.int64)
    values = np.ones((len(terms), dim), dtype=np.complex64)
    for p_idx, term in enumerate(terms):
        row = columns.copy()
        phase = np.ones(dim, dtype=np.complex64)
        for axis, qubit in term:
            bit = (columns >> (n_qubits - 1 - qubit)) & 1
            if axis in ("X", "Y"):
                row ^= 1 << (n_qubits - 1 - qubit)
            if axis == "Y":
                phase *= np.where(bit == 0, 1j, -1j).astype(np.complex64)
            elif axis == "Z":
                phase *= np.where(bit == 0, 1.0, -1.0).astype(np.complex64)
        rows[p_idx] = row
        values[p_idx] = phase

    result = (
        torch.as_tensor(rows, dtype=torch.long, device=device),
        torch.as_tensor(values, dtype=torch.complex64, device=device),
    )
    _SPARSE_PAULI_CACHE[key] = result
    return result


def _expectations_sparse(state: torch.Tensor, indices: np.ndarray) -> torch.Tensor:
    rows, values = _build_sparse_paulis(int(round(np.log2(state.shape[-1]))), state.device)
    index = torch.as_tensor(indices, dtype=torch.long, device=state.device)
    rows = rows[index]
    values = values[index]
    return torch.real((torch.conj(state[:, rows]) * values.unsqueeze(0) * state.unsqueeze(1)).sum(-1)).float()


def _data_upload_matrices_batched(values: torch.Tensor) -> torch.Tensor:
    half = values.to(torch.float64) / 2
    cos, sin = torch.cos(half), torch.sin(half)
    zero = torch.zeros_like(cos[:, 0])

    def stack(a, b, c, d):
        return torch.stack((torch.stack((a, b), -1), torch.stack((c, d), -1)), -2).to(torch.complex128)

    ry0 = stack(cos[:, 0], -sin[:, 0], sin[:, 0], cos[:, 0])
    rz = stack(torch.complex(cos[:, 1], -sin[:, 1]), zero, zero, torch.complex(cos[:, 1], sin[:, 1]))
    rx = stack(cos[:, 2], torch.complex(zero, -sin[:, 2]), torch.complex(zero, -sin[:, 2]), cos[:, 2])
    ry1 = stack(cos[:, 3], -sin[:, 3], sin[:, 3], cos[:, 3])
    return (ry1 @ rx @ rz @ ry0).to(torch.complex64)


def _apply_gate_batched(state: torch.Tensor, gate: torch.Tensor, qubits: list[int]) -> torch.Tensor:
    n_targets = len(qubits)
    src = [1 + int(q) for q in qubits]
    dst = list(range(state.ndim - n_targets, state.ndim))
    moved = torch.movedim(state, src, dst)
    shape = moved.shape
    moved = moved.reshape(shape[0], -1, 1 << n_targets)
    moved = torch.matmul(moved, gate.transpose(-1, -2))
    return torch.movedim(moved.reshape(shape), dst, src)


class TaskConceptModelWrapper(_original.TaskConceptModelWrapper):
    # [MOD] Avoid the base wrapper's dense 4^n Pauli cache and run batches on the model device.
    def __init__(self, base_model, *args, **kwargs):
        nn.Module.__init__(self)
        self.model = base_model
        self.repr_mode = kwargs.pop("repr_mode", args[0] if args else "pullback")
        self.args = base_model.args
        self.design = base_model.design
        self.random_seed = int(kwargs.pop("random_seed", 42))
        self.pullback_target_mode = kwargs.pop("pullback_target_mode", "z_sum")
        self.concept_layer = int(kwargs.pop("concept_layer", -1))
        self.pullback_sparse_top_n = int(kwargs.pop("pullback_sparse_top_n", 0))
        self.return_numpy = bool(kwargs.pop("return_numpy", False))
        random_top_n = kwargs.pop("random_top_n", None)
        self._pullback_observable_names = _observable_names(int(self.args.n_qubits))
        self._pullback_observable_indices = None
        if random_top_n is None:
            random_top_n = self.args.n_qubits
        rng = np.random.default_rng(self.random_seed)
        self._random_indices = np.asarray(
            rng.choice(len(self._pullback_observable_names), size=min(int(random_top_n), len(self._pullback_observable_names)), replace=False),
            dtype=np.int64,
        )
        self._forward_accepts_task_args = False

    @property
    def q_params_rot(self):
        return self.model.QuantumLayer.q_params_rot

    @property
    def q_params_enta(self):
        return self.model.QuantumLayer.q_params_enta

    def _model_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self._model_device())
        if x.ndim == 3 and x.shape[1:] == (self.args.n_qubits, 4):
            return x
        if x.ndim > 2:
            x = x.flatten(1)
        if x.ndim == 2 and x.shape[1] != self.args.n_qubits * 4:
            x = self.model.fc(x)
        return x.reshape(x.shape[0], self.args.n_qubits, 4)

    def _selected_design(self):
        return self.design if self.concept_layer == -1 else [op for op in self.design if int(op[2]) <= self.concept_layer]

    def _remaining_design(self):
        return [] if self.concept_layer == -1 else [op for op in self.design if int(op[2]) > self.concept_layer]

    def _apply_design_batched(self, design, x_proc: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        q_rot = self.q_params_rot.detach()
        q_enta = self.q_params_enta.detach()
        for op_type, wires, layer in design:
            if op_type == "U3":
                theta = q_rot[layer, wires[0]].detach().cpu().numpy()
                gate = torch.as_tensor(_original._u3_matrix(*theta), dtype=torch.complex64, device=state.device)
                state = _apply_gate_batched(state, gate, [int(wires[0])])
            elif op_type == "C(U3)":
                control, target = map(int, wires)
                theta = q_enta[layer, control].detach().cpu().numpy()
                gate = torch.as_tensor(_original._cu3_matrix(*theta), dtype=torch.complex64, device=state.device)
                state = _apply_gate_batched(state, gate, [control, target])
            elif op_type == "data":
                qubit = int(wires[0])
                gate = _data_upload_matrices_batched(x_proc[:, qubit])
                state = _apply_gate_batched(state, gate, [qubit])
        return state

    def _statevectors_batched(self, x_proc: torch.Tensor) -> torch.Tensor:
        n_qubits = int(self.args.n_qubits)
        bsz, dim = x_proc.shape[0], 1 << n_qubits
        state = torch.zeros((bsz, dim), dtype=torch.complex64, device=x_proc.device)
        state[:, 0] = 1
        state = state.reshape([bsz] + [2] * n_qubits + [1])
        with torch.no_grad():
            state = self._apply_design_batched(self._selected_design(), x_proc, state)
        return state.reshape(bsz, dim)

    def _remaining_unitaries_batched(self, x_proc: torch.Tensor) -> torch.Tensor:
        n_qubits = int(self.args.n_qubits)
        dim = 1 << n_qubits
        budget_bytes = 64 * 1024 * 1024
        block_size = max(1, min(32, budget_bytes // (dim * dim * 8)))
        outputs = []
        for start in range(0, x_proc.shape[0], block_size):
            x_block = x_proc[start:start + block_size]
            identity = torch.eye(dim, dtype=torch.complex64, device=x_proc.device)
            state = identity.unsqueeze(0).expand(x_block.shape[0], -1, -1).reshape(
                [x_block.shape[0]] + [2] * n_qubits + [dim]
            )
            with torch.no_grad():
                state = self._apply_design_batched(self._remaining_design(), x_block, state)
            outputs.append(state.reshape(x_block.shape[0], dim, dim))
        return torch.cat(outputs, dim=0)

    def _get_statevector(self, x_proc: torch.Tensor) -> np.ndarray:
        return self._statevectors_batched(x_proc).detach().cpu().numpy()

    def _get_pullback(self, x_proc: torch.Tensor) -> np.ndarray:
        if self._pullback_observable_indices is None:
            raise ValueError("Set pullback observables before requesting a pullback representation.")
        state = self._statevectors_batched(x_proc)
        feat = _expectations_sparse(state, self._pullback_observable_indices)
        if self.pullback_sparse_top_n > 0:
            keep = min(self.pullback_sparse_top_n, feat.shape[1])
            mask = torch.zeros_like(feat, dtype=torch.bool)
            mask.scatter_(1, torch.topk(feat.abs(), keep, dim=1).indices, True)
            feat = feat.masked_fill(~mask, 0)
        return feat.detach().cpu().numpy().astype(np.float32, copy=False)

    def set_pullback_observables(self, observable_indices: np.ndarray) -> None:
        idx = np.asarray(observable_indices, dtype=np.int64)
        if idx.ndim != 1 or not idx.size or np.any(idx < 0) or np.any(idx >= len(self._pullback_observable_names)):
            raise ValueError("observable_indices must be a non-empty, in-range 1D array")
        self._pullback_observable_indices = idx
        self._pullback_observable_names = _observable_names(int(self.args.n_qubits))

    def _observable_indices_for_repr(self, repr_mode: str) -> np.ndarray:
        if repr_mode == "random":
            return self._random_indices
        if repr_mode == "pullback" and self._pullback_observable_indices is not None:
            return self._pullback_observable_indices
        raise ValueError(f"No observable indices are set for representation {repr_mode!r}")

    def _get_local_observable_features(self, x_proc: torch.Tensor) -> np.ndarray:
        if self.repr_mode == "random":
            indices = self._random_indices
        else:
            index_by_name = {name: idx for idx, name in enumerate(self._pullback_observable_names)}
            if self.repr_mode in {"local_x", "local_y", "local_z"}:
                axis = self.repr_mode[-1].upper()
                indices = np.asarray([index_by_name[f"{axis}{q}"] for q in range(self.args.n_qubits)])
            elif self.repr_mode == "local_zz":
                indices = np.asarray([index_by_name[f"Z{i}Z{j}"] for i in range(self.args.n_qubits) for j in range(i + 1, self.args.n_qubits)])
            else:
                raise ValueError(f"Unsupported representation: {self.repr_mode}")
        return _expectations_sparse(self._statevectors_batched(x_proc), indices).cpu().numpy()

    def input_to_representation(self, x: torch.Tensor) -> torch.Tensor:
        x_proc = self.preprocess(x)
        if self.repr_mode == "statevector":
            out = self._statevectors_batched(x_proc).detach().cpu().numpy()
        elif self.repr_mode == "pullback":
            out = self._get_pullback(x_proc)
        else:
            out = self._get_local_observable_features(x_proc)
        if self.return_numpy:
            return out
        return torch.as_tensor(out, dtype=torch.float32, device=x.device)


SeerConceptModelWrapper = TaskConceptModelWrapper


def _target_diagonal(model, mode: str, target_label: int | None = None) -> np.ndarray:
    n_qubits = int(model.args.n_qubits)
    dim = 1 << n_qubits
    basis = np.arange(dim, dtype=np.int64)
    z_values = np.stack([
        1.0 - 2.0 * ((basis >> (n_qubits - 1 - q)) & 1)
        for q in range(n_qubits)
    ])
    if mode == "z_sum":
        return z_values.mean(axis=0).astype(np.float32)
    if mode == "class_z":
        if target_label is None:
            raise ValueError("target_label is required for class_z")
        return z_values[int(target_label)].astype(np.float32)
    if mode == "class_margin":
        if target_label is None:
            raise ValueError("target_label is required for class_margin")
        others = [idx for idx in range(n_qubits) if idx != int(target_label)]
        return (z_values[int(target_label)] - z_values[others].mean(axis=0)).astype(np.float32)
    if mode == "head_absorbed":
        head = getattr(getattr(model, "model", model), "head", None)
        if not isinstance(head, nn.Linear):
            raise ValueError("head_absorbed requires a linear model head")
        weights = head.weight.detach().cpu().numpy()
        class_idx = 0 if target_label is None else int(target_label)
        rest = [idx for idx in range(weights.shape[0]) if idx != class_idx]
        coeff = weights[class_idx] - weights[rest].mean(axis=0)
        return (coeff @ z_values).astype(np.float32)
    return np.diag(_original.build_target_observable(n_qubits, mode=mode, target_label=target_label, model=model)).real.astype(np.float32)


def build_target_observable(n_qubits: int, mode: str = "z_sum", target_label: int | None = None,
                            digits_of_interest: list[int] | None = None, model=None) -> np.ndarray:
    if mode in {"z_sum", "class_z", "class_margin", "head_absorbed"}:
        if model is None:
            class _TaskView:
                class _Args:
                    pass
                args = _Args()
            model = _TaskView()
            model.args.n_qubits = n_qubits
        return np.diag(_target_diagonal(model, mode, target_label)).astype(np.complex64)
    return _original.build_target_observable(n_qubits, mode, target_label, digits_of_interest, model)


def _compute_pullback_coefficients_over_set(model, x_set: np.ndarray, target_mode: str = "z_sum",
                                             y_set: np.ndarray | None = None,
                                             class_idx: int | None = None) -> tuple[np.ndarray, list[str]]:
    x_set = np.asarray(x_set, dtype=np.float32)
    if not len(x_set):
        raise ValueError("x_set must contain at least one sample")
    if target_mode in {"class_z", "class_margin"} and y_set is None and class_idx is None:
        raise ValueError(f"{target_mode} requires y_set or class_idx")
    if y_set is not None and len(y_set) != len(x_set):
        raise ValueError("y_set and x_set must have the same number of samples")

    wrapper = model if isinstance(model, TaskConceptModelWrapper) else None
    if wrapper is None:
        wrapper = TaskConceptModelWrapper(model, repr_mode="pullback", concept_layer=-1)
    device = wrapper._model_device()
    x_tensor = torch.as_tensor(x_set, dtype=torch.float32, device=device)
    x_proc = wrapper.preprocess(x_tensor)
    n_qubits = int(wrapper.args.n_qubits)
    dim = 1 << n_qubits
    rows, values = _build_sparse_paulis(n_qubits, device)
    cols = torch.arange(dim, device=device)
    batch_size = max(1, min(32, (64 * 1024 * 1024) // (dim * dim * 8)))
    coeff_chunks = []
    for start in range(0, len(x_proc), batch_size):
        block = x_proc[start:start + batch_size]
        unitaries = wrapper._remaining_unitaries_batched(block)
        labels = [class_idx] * len(block) if class_idx is not None else (None if y_set is None else y_set[start:start + len(block)])
        if target_mode == "head_absorbed" and class_idx is None:
            target_diag = _target_diagonal(wrapper, target_mode, 0)
            targets = torch.as_tensor(target_diag, dtype=torch.float32, device=device)
        elif labels is None:
            target_diag = _target_diagonal(wrapper, target_mode, class_idx)
            targets = torch.as_tensor(target_diag, dtype=torch.float32, device=device)
        else:
            target_rows = np.stack([_target_diagonal(wrapper, target_mode, int(label)) for label in labels])
            targets = torch.as_tensor(target_rows, dtype=torch.float32, device=device)
        if targets.ndim == 1:
            pulled = unitaries.conj().transpose(1, 2) @ (targets[None, :, None] * unitaries)
        else:
            pulled = unitaries.conj().transpose(1, 2) @ (targets[:, :, None] * unitaries)
        picked = pulled[:, rows, cols]
        coeff = torch.real((torch.conj(values).unsqueeze(0) * picked).sum(-1)) / dim
        coeff_chunks.append(coeff.detach().cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(coeff_chunks, axis=0), _observable_names(n_qubits)


def _select_top_pullback_observables_over_set(model, x_set: np.ndarray, top_n: int,
                                              target_mode: str = "z_sum", aggregate: str = "mean_abs",
                                              y_set: np.ndarray | None = None):
    coeffs, names = _compute_pullback_coefficients_over_set(model, x_set, target_mode, y_set=y_set)
    if aggregate == "mean_abs":
        scores = np.mean(np.abs(coeffs), axis=0)
    elif aggregate == "mean_square":
        scores = np.mean(coeffs ** 2, axis=0)
    elif aggregate == "abs_mean":
        scores = np.abs(np.mean(coeffs, axis=0))
    else:
        raise ValueError(f"Unsupported aggregate rule: {aggregate}")
    indices = np.argsort(-scores)[:min(int(top_n), len(names))]
    return indices.astype(np.int64), [names[int(idx)] for idx in indices]


def _select_top_observable_indices(model, x_input: np.ndarray, repr_mode: str, random_seed: int,
                                   top_n: int, target_mode: str, aggregate: str,
                                   y_input: np.ndarray | None = None):
    if repr_mode == "pullback":
        return _select_top_pullback_observables_over_set(model, x_input, top_n, target_mode, aggregate, y_input)
    names = _observable_names(int(model.args.n_qubits))
    rng = np.random.default_rng(int(random_seed))
    indices = rng.choice(len(names), size=min(int(top_n), len(names)), replace=False)
    return np.asarray(indices, dtype=np.int64), [names[int(idx)] for idx in indices]


def _compute_head_pullback_coefficients_per_class(model, x_set: np.ndarray, n_classes: int | None = None):
    base_model = getattr(model, "model", model)
    default_classes = getattr(getattr(base_model, "head", None), "out_features", 2)
    n_classes = int(n_classes or getattr(model.args, "n_classes", default_classes))
    wrapper = model if isinstance(model, TaskConceptModelWrapper) else TaskConceptModelWrapper(model)
    device = wrapper._model_device()
    x_tensor = torch.as_tensor(np.asarray(x_set, dtype=np.float32), device=device)
    x_proc = wrapper.preprocess(x_tensor)
    n_qubits = int(wrapper.args.n_qubits)
    dim = 1 << n_qubits
    rows, values = _build_sparse_paulis(n_qubits, device)
    cols = torch.arange(dim, device=device)
    batch_size = max(1, min(32, (64 * 1024 * 1024) // (dim * dim * 8)))
    coeff_chunks = []
    target_diagonals = [
        torch.as_tensor(_target_diagonal(wrapper, "head_absorbed", class_idx), dtype=torch.float32, device=device)
        for class_idx in range(n_classes)
    ]
    for start in range(0, len(x_proc), batch_size):
        block = x_proc[start:start + batch_size]
        unitaries = wrapper._remaining_unitaries_batched(block)
        class_coefficients = []
        for target in target_diagonals:
            pulled = unitaries.conj().transpose(1, 2) @ (target[None, :, None] * unitaries)
            picked = pulled[:, rows, cols]
            class_coefficients.append(torch.real((torch.conj(values).unsqueeze(0) * picked).sum(-1)) / dim)
        coeff_chunks.append(torch.stack(class_coefficients, dim=1).detach().cpu().numpy().astype(np.float32, copy=False))
    coeffs = np.concatenate(coeff_chunks, axis=0)
    return coeffs, _observable_names(int(model.args.n_qubits))


def generate_full_circuit(n_qubits: int, n_layers: int):
    single = [[q] + [1] * (2 * n_layers) for q in range(1, n_qubits + 1)]
    enta = [[q] + [q % n_qubits + 1] * n_layers for q in range(1, n_qubits + 1)]
    return single, enta


def load_or_generate_circuits(cache_path: Path, n_qubits: int, n_layers: int, n_circuits: int = 10):
    cache_path = Path(cache_path)
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as file:
            circuits = json.load(file)
        expected_width = 1 + 2 * n_layers
        for circuit in circuits:
            single, enta = circuit
            if len(single) != n_qubits or len(enta) != n_qubits or any(len(row) != expected_width for row in single) or any(len(row) != n_layers + 1 for row in enta):
                raise ValueError(f"Cached circuit dimensions do not match {n_qubits} qubits and {n_layers} layers: {cache_path}")
        if len(circuits) != n_circuits:
            raise ValueError(f"Expected {n_circuits} circuits in {cache_path}, found {len(circuits)}")
        # [MOD] json.load returns lists and generate_full_circuit a tuple; compare both as lists,
        # otherwise the cache never matches and is rewritten on every run.
        # [ORIG] if circuits and circuits[0] == generate_full_circuit(n_qubits, n_layers):
        if circuits and circuits[0] == list(generate_full_circuit(n_qubits, n_layers)):
            return circuits
        logging.warning("The first cached circuit is not full; regenerating %s", cache_path)

    if n_circuits < 1:
        raise ValueError("n_circuits must be at least one")
    random_state = random.getstate()
    try:
        random.seed(42)
        full = generate_full_circuit(n_qubits, n_layers)
        if n_circuits > 1:
            rest = _original.generate_random_circuits(n_qubits, n_layers, n_circuits - 1)
            rest = [rest] if n_circuits == 2 else list(rest)
            circuits = [full] + rest
        else:
            circuits = [full]
    finally:
        random.setstate(random_state)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as file:
        json.dump(circuits, file, indent=2)
    logging.info("Generated %d circuit definitions at %s", len(circuits), cache_path)
    return circuits


# [MOD] Preserve common helper imports from the original module.
generate_random_circuits = _original.generate_random_circuits
_build_xyz_zz_observables = _original._build_xyz_zz_observables
