"""Task-configurable model extensions; the original FusionModel.py stays unchanged."""

import logging
import pathlib

import torch
import torch.nn as nn

from models import FusionModel as _original


class TQLayer(_original.TQLayer):
    # [MOD] Reshape uploaded features using the configured qubit count.
    def forward(self, x):
        bsz = x.shape[0]
        x = x.reshape(bsz, self.n_wires, 4)
        qdev = _original.tq.QuantumDevice(n_wires=self.n_wires, bsz=bsz, device=x.device)

        for op_type, wires, layer in self.design:
            if op_type == "U3":
                qubit = wires[0]
                params = self.q_params_rot[layer][qubit].unsqueeze(0)
                _original.tqf.u3(qdev, wires=wires, params=params)
            elif op_type == "C(U3)":
                control = wires[0]
                params = self.q_params_enta[layer][control].unsqueeze(0)
                _original.tqf.cu3(qdev, wires=wires, params=params)
            elif op_type == "data":
                qubit = int(wires[0])
                self.uploading[qubit](qdev, x[:, qubit])

        return self.measure(qdev)


class QNet(_original.QNet):
    # [MOD] Build encoder and readout dimensions from the selected task settings.
    def __init__(self, arguments, design):
        nn.Module.__init__(self)
        self.args = arguments
        self.design = design
        self.criterion = nn.CrossEntropyLoss()
        self.QuantumLayer = TQLayer(arguments, design)
        input_dim = int(getattr(arguments, "input_dim", 26))
        n_features = 4 * int(arguments.n_qubits)
        n_classes = int(getattr(arguments, "n_classes", 2))
        self.fc = nn.Linear(input_dim, n_features)
        self.head = nn.Linear(int(arguments.n_qubits), n_classes)

    def _flatten_input(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1)

    # [MOD] Share the configurable image / feature encoder with classification.
    def forward(self, x):
        features = self.fc(self._flatten_input(x))
        logits = self.head(self.QuantumLayer(features))
        return _original.F.log_softmax(logits, dim=1)

    # [MOD] Use the same task-specific input path for post-hoc concept coordinates.
    def input_to_representation(self, x):
        return self.QuantumLayer(self.fc(self._flatten_input(x)))

    # [MOD] MNIST uses validation accuracy for checkpoint selection; test is evaluated once.
    def fit(
        self,
        device: torch.device,
        train_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        save_dir: pathlib.Path,
        lr: float = 1e-3,
        n_epoch: int = 50,
        patience: int = 10,
        checkpoint_interval: int = -1,
        val_loader: torch.utils.data.DataLoader | None = None,
    ) -> None:
        if val_loader is None:
            # [ORIG] Keep the original SEER training behaviour when no validation set is supplied.
            return super().fit(
                device,
                train_loader,
                test_loader,
                save_dir,
                lr=lr,
                n_epoch=n_epoch,
                patience=patience,
                checkpoint_interval=checkpoint_interval,
            )

        save_dir = pathlib.Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)
        best_val_acc = float("-inf")
        waiting_epoch = 0

        for epoch in range(n_epoch):
            train_loss = self.train_epoch(device, train_loader, optimizer)
            val_loss, val_acc = self.test_epoch(device, val_loader)
            logging.info(
                f"Epoch {epoch + 1}/{n_epoch} \t Train Loss {train_loss:.3g} \t "
                f"Validation Loss {val_loss:.3g} \t Validation Accuracy {val_acc * 100:.3g}%"
            )
            if val_acc > best_val_acc:
                logging.info(f"Saving the best validation model in {save_dir}")
                self.cpu()
                self.save(save_dir)
                self.to(device)
                best_val_acc = float(val_acc)
                waiting_epoch = 0
            else:
                waiting_epoch += 1
                logging.info(f"No validation improvement \t Patience {waiting_epoch} / {patience}")
                if waiting_epoch >= patience:
                    logging.info("Early stopping activated")
                    break

        checkpoint_path = save_dir / "vqc_model.pt"
        self.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=True)
        test_loss, test_acc = self.test_epoch(device, test_loader)
        logging.info(f"Final test evaluation: loss={test_loss:.4f}, accuracy={test_acc:.4f}")


# [MOD] Keep the original circuit encoding helpers available from the compatibility module.
single_enta_to_design = _original.single_enta_to_design
gen_arch = _original.gen_arch
