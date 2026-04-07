import torch
import torch.nn.functional as F

def nce_energy_loss(E: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """
    E: [B, B] energies (lower is better), positives are diagonal.
    logits = -E/tau
    """
    logits = -E / tau
    labels = torch.arange(E.size(0), device=E.device)
    li2t = F.cross_entropy(logits, labels)
    lt2i = F.cross_entropy(logits.t(), labels)
    return 0.5 * (li2t + lt2i)

def curvature_regularizer(energy_fn, zi, zt, sigma=0.03, n_samples=1):
    """
    Finite-difference smoothness: encourage energy surface not too sharp.
    """
    reg = 0.0
    for _ in range(n_samples):
        di = torch.randn_like(zi) * sigma
        dt = torch.randn_like(zt) * sigma
        e0 = energy_fn(zi, zt)
        e1 = energy_fn(zi + di, zt + dt)
        denom = (di.pow(2).sum(dim=-1) + dt.pow(2).sum(dim=-1)).clamp_min(1e-6)
        reg = reg + ((e1 - e0).pow(2) / denom).mean()
    return reg / n_samples