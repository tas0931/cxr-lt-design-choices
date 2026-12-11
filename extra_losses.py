import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class LDAMLoss(nn.Module):
    def __init__(self, pos_counts, max_m=1.0, beta=0.9999):
        super().__init__()
        n = torch.as_tensor(pos_counts, dtype=torch.float32).clamp(min=1)
        m = 1.0 / n ** 0.25
        self.register_buffer("margin", m * (max_m / m.max()))
        eff = (1.0 - beta ** n) / (1.0 - beta)
        w = 1.0 / eff
        self.register_buffer("drw_weight", w / w.mean())
        self.drw = False

    def forward(self, logits, y):
        z = logits - y * self.margin
        if not self.drw:
            return F.binary_cross_entropy_with_logits(z, y)

        loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        w = torch.where(y > 0, self.drw_weight.expand_as(y), torch.ones_like(y))
        return (w * loss).mean()

class DBLoss(nn.Module):
    def __init__(self, pos_counts, n_total, alpha=0.1, beta=10.0, mu=0.3, kappa=0.05, lam=2.0):
        super().__init__()
        n = torch.as_tensor(pos_counts, dtype=torch.float32).clamp(min=1)
        self.register_buffer("inv_n", 1.0 / n)
        prior = (n / n_total).clamp(1e-6, 1 - 1e-6)
        self.register_buffer("nu", kappa * torch.log(prior / (1 - prior)))
        self.alpha, self.beta, self.mu, self.lam = alpha, beta, mu, lam

    def forward(self, logits, y):

        p_inst = (y * self.inv_n).sum(1, keepdim=True).clamp(min=1e-12)
        r = self.inv_n / p_inst
        w = self.alpha + torch.sigmoid(self.beta * (r - self.mu))
        z = logits - self.nu
        pos = y * F.softplus(-z)
        neg = (1 - y) * F.softplus(self.lam * z) / self.lam
        return (w * (pos + neg)).mean()
