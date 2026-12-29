"""Classical MLP replacement for the MNIST VQC comparison."""

import logging
import pathlib

import torch
import torch.nn as nn

from models.FusionModel_new import QNet


class MLPLayer(nn.Module):
    # [MOD] Replace four VQC layers with trainable affine layers and bounded tanh activations.
    def __init__(self, input_dim: int, width: int, n_classes: int, n_layers: int):
        super().__init__()
        if n_layers < 2:
            raise ValueError("The MLP must have at least two layers to expose a concept representation.")
        dimensions = [input_dim] + [width] * (n_layers - 1) + [n_classes]
        self.layers = nn.ModuleList(
            nn.Linear(dimensions[index], dimensions[index + 1])
            for index in range(n_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x

    def representation(self, x: torch.Tensor, layer_index: int) -> torch.Tensor:
        if not 0 <= layer_index < len(self.layers) - 1:
            raise ValueError(
                f"MLP concept layer must be in [0, {len(self.layers) - 2}], got {layer_index}."
            )
        for index, layer in enumerate(self.layers):
            x = torch.tanh(layer(x))
            if index == layer_index:
                return x
        raise RuntimeError("The requested MLP concept representation was not produced.")


class MLPNet(QNet):
    # [MOD] Reuse QNet's train/test epochs while replacing its quantum layer with a classical MLP.
    def __init__(self, arguments):
        nn.Module.__init__(self)
        self.args = arguments
        self.design = None
        self.criterion = nn.CrossEntropyLoss()
        n_features = 4 * int(arguments.n_qubits)
        n_classes = int(arguments.n_classes)
        self.fc = nn.Linear(int(arguments.input_dim), n_features)
        self.MLPLayer = MLPLayer(
            n_features,
            int(arguments.mlp_width),
            n_classes,
            int(arguments.mlp_layers),
        )
        self.head = nn.Linear(n_classes, n_classes)
        self.concept_layer = int(arguments.mlp_concept_layer)
        if not 0 <= self.concept_layer < len(self.MLPLayer.layers) - 1:
            raise ValueError(
                f"mlp_concept_layer must be in [0, {len(self.MLPLayer.layers) - 2}], "
                f"got {self.concept_layer}."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.fc(x.reshape(x.shape[0], -1))
        logits = self.head(self.MLPLayer(features))
        return torch.nn.functional.log_softmax(logits, dim=1)

    def input_to_representation(self, x: torch.Tensor) -> torch.Tensor:
        features = self.fc(x.reshape(x.shape[0], -1))
        return self.MLPLayer.representation(features, self.concept_layer)

    def save(self, directory: pathlib.Path) -> None:
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "mlp_model.pt")

    # [MOD] Match VQC validation-based checkpoint selection but use an unambiguous MLP filename.
    def fit(
        self,
        device: torch.device,
        train_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        save_dir: pathlib.Path,
        lr: float = 1e-3,
        n_epoch: int = 50,
        patience: int = 15,
        val_loader: torch.utils.data.DataLoader | None = None,
    ) -> None:
        if val_loader is None:
            raise ValueError("MLP training requires a validation loader for checkpoint selection.")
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

        checkpoint_path = save_dir / "mlp_model.pt"
        self.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=True)
        test_loss, test_acc = self.test_epoch(device, test_loader)
        logging.info(f"Final test evaluation: loss={test_loss:.4f}, accuracy={test_acc:.4f}")