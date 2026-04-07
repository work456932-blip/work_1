import os
import random
import numpy as np
import torch

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

@torch.no_grad()
def chunked_energy_matrix(energy_fn, ZI: torch.Tensor, ZT: torch.Tensor, chunk_i: int = 512, chunk_t: int = 512):
    """
    Compute E[i, j] = energy_fn(ZI[i], ZT[j]) in chunks to avoid OOM.
    ZI: [Ni, D], ZT: [Nt, D]
    returns: [Ni, Nt] on CPU
    """
    device = next(energy_fn.parameters()).device
    Ni, D = ZI.shape
    Nt, _ = ZT.shape
    out = torch.empty((Ni, Nt), dtype=torch.float32, device="cpu")

    for i0 in range(0, Ni, chunk_i):
        i1 = min(i0 + chunk_i, Ni)
        zi = ZI[i0:i1].to(device)
        for j0 in range(0, Nt, chunk_t):
            j1 = min(j0 + chunk_t, Nt)
            zt = ZT[j0:j1].to(device)

            # broadcast pairs: [bi, bt, D] -> flatten to [bi*bt, D]
            bi = zi.size(0)
            bt = zt.size(0)
            zi2 = zi[:, None, :].expand(bi, bt, D).reshape(bi * bt, D)
            zt2 = zt[None, :, :].expand(bi, bt, D).reshape(bi * bt, D)

            e = energy_fn(zi2, zt2).view(bi, bt).detach().float().cpu()
            out[i0:i1, j0:j1] = e

    return out