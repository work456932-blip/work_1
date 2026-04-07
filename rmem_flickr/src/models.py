import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyHead(nn.Module):
    """
    Learnable joint energy E(zi, zt).
    Inputs:
      zi, zt: [N, D]
    Output:
      energy: [N] (scalar per pair)
    """
    def __init__(self, dim: int, hidden: int = 1024, dropout: float = 0.1):
        super().__init__()
        in_dim = dim * 4
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, zi: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
        h = torch.cat([zi, zt, zi * zt, (zi - zt).abs()], dim=-1)
        return self.net(h).squeeze(-1)


class TempHead(nn.Module):
    """
    s = alpha * cos(zi, zt) + bias
    """
    def __init__(self, init_alpha: float = 1.0, init_bias: float = 0.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        self.bias = nn.Parameter(torch.tensor(float(init_bias)))

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        return self.alpha * S + self.bias


class BilinearHead(nn.Module):
    """
    s(i,t) = (zi W) dot zt
    """
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, zi: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
        return (self.proj(zi) * zt).sum(dim=-1)


class ProjHead(nn.Module):
    """
    Two-tower projection:
      zi' = MLP_i(zi), zt' = MLP_t(zt)
      s = cos(zi', zt')
    """
    def __init__(self, dim: int, hidden: int = 512, out_dim: int = None, dropout: float = 0.0):
        super().__init__()
        out_dim = dim if out_dim is None else out_dim
        self.hidden = hidden
        self.out_dim = out_dim

        def mlp():
            return nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, out_dim),
            )

        self.img_proj = mlp()
        self.txt_proj = mlp()

    def forward(self, zi: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
        zi2 = self.img_proj(zi)
        zt2 = self.txt_proj(zt)
        zi2 = zi2 / zi2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        zt2 = zt2 / zt2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return (zi2 * zt2).sum(dim=-1)


class QARGScorer(nn.Module):
    """
    Query-Adaptive Residual Gating (QARG)

    modes:
        full        : original method (default, backward compatible)
        t_only      : gate only text
        i_only      : gate only image
        no_gate     : remove gating (CLIP baseline)
        linear_gate : remove tanh nonlinearity
    """

    def __init__(
        self,
        dim: int,
        hidden: int = 512,
        alpha: float = 0.2,
        dropout: float = 0.0,
        mode: str = "full"
    ):
        super().__init__()

        self.dim = dim
        self.hidden = hidden
        self.alpha = float(alpha)
        self.mode = mode

        def gate_mlp():
            return nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            )

        self.gate_t = gate_mlp()
        self.gate_i = gate_mlp()

    def _apply_gate(self, z: torch.Tensor, net: nn.Module):

        if self.mode == "linear_gate":
            g = 1.0 + self.alpha * net(z)

        else:
            g = 1.0 + self.alpha * torch.tanh(net(z))

        z_hat = F.normalize(z * g, dim=-1)

        return z_hat, g

    def forward(self, ZI: torch.Tensor, ZT: torch.Tensor, tau: float = 0.07):

        # ---------- no gate baseline ----------
        if self.mode == "no_gate":

            ZI_hat = F.normalize(ZI, dim=-1)
            ZT_hat = F.normalize(ZT, dim=-1)

            logits_t2i = (ZT_hat @ ZI_hat.t()) / tau
            logits_i2t = (ZI_hat @ ZT_hat.t()) / tau

            gate_reg = torch.zeros((), device=ZI.device)

            return logits_t2i, logits_i2t, gate_reg

        # ---------- text only ----------
        if self.mode == "t_only":

            ZT_hat, g_t = self._apply_gate(ZT, self.gate_t)

            ZI_hat = F.normalize(ZI, dim=-1)

            logits_t2i = (ZT_hat @ ZI_hat.t()) / tau
            logits_i2t = (ZI_hat @ ZT_hat.t()) / tau

            gate_reg = (g_t - 1.0).pow(2).mean()

            return logits_t2i, logits_i2t, gate_reg

        # ---------- image only ----------
        if self.mode == "i_only":

            ZI_hat, g_i = self._apply_gate(ZI, self.gate_i)

            ZT_hat = F.normalize(ZT, dim=-1)

            logits_t2i = (ZT_hat @ ZI_hat.t()) / tau
            logits_i2t = (ZI_hat @ ZT_hat.t()) / tau

            gate_reg = (g_i - 1.0).pow(2).mean()

            return logits_t2i, logits_i2t, gate_reg

        # ---------- full (original behaviour) ----------

        ZT_hat, g_t = self._apply_gate(ZT, self.gate_t)
        ZI_hat, g_i = self._apply_gate(ZI, self.gate_i)

        logits_t2i = (ZT_hat @ ZI_hat.t()) / tau
        logits_i2t = (ZI_hat @ ZT_hat.t()) / tau

        gate_reg = (g_t - 1.0).pow(2).mean() + (g_i - 1.0).pow(2).mean()

        return logits_t2i, logits_i2t, gate_reg