# [MOD] Minimal adversarial attacker for the MNIST TCAR Appendix G experiment.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.optim import Adam


class Attacker:
    def __init__(self, target: nn.Module, n_steps: int, eps: float, device: torch.device, lr: float = 1e-3):
        self.target = target
        self.n_steps = int(n_steps)
        self.eps = float(eps)
        self.device = device
        self.lr = float(lr)

    def make_adversarial_example(self, x: torch.Tensor, target_probabilities: torch.Tensor) -> torch.Tensor:
        self.target.eval()
        target_probabilities = target_probabilities.detach()
        delta = Parameter(torch.zeros_like(x, device=self.device))
        optimizer = Adam([delta], lr=self.lr)
        for _ in range(self.n_steps):
            optimizer.zero_grad()
            candidate = (x + delta.clamp(-self.eps, self.eps)).clamp(0, 1)
            output = self.target(candidate)
            # [MOD] The target is the clean model probability, matching the paper's objective.
            loss = -F.cross_entropy(output, target_probabilities)
            loss.backward()
            optimizer.step()

        # [MOD] Clamp the returned delta too, so the declared L-infinity bound is guaranteed.
        # [ORIG] return (x + delta).clamp(0, 1).detach()
        return (x + delta.clamp(-self.eps, self.eps)).clamp(0, 1).detach()