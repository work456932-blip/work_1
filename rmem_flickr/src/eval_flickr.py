# src/eval_flickr1k.py
import os
import csv
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import open_clip

from data_flickr1k import build_flickr1k
from models import EnergyHead, TempHead, BilinearHead, ProjHead, QARGScorer
from utils import chunked_energy_matrix


@torch.no_grad()
def encode_all(clip_model, dl, device):
    all_zi = []
    all_zt = []
    gt_txt_indices = []
    gt_img_index_of_txt = []

    cap_counter = 0
    img_counter = 0

    for batch in tqdm(dl, desc="Encoding"):
        images = batch["image"].to(device, non_blocking=True)         # [B,3,224,224]
        texts_all = batch["texts_all"].to(device, non_blocking=True)  # [B,5,T]
        B = images.size(0)

        zi = clip_model.encode_image(images)
        zi = zi / zi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        all_zi.append(zi.detach().cpu())

        texts_flat = texts_all.view(B * 5, -1)
        zt = clip_model.encode_text(texts_flat)
        zt = zt / zt.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        all_zt.append(zt.detach().cpu())

        for b in range(B):
            idxs = list(range(cap_counter + b * 5, cap_counter + (b + 1) * 5))
            gt_txt_indices.append(idxs)
            for _ in range(5):
                gt_img_index_of_txt.append(img_counter + b)

        cap_counter += B * 5
        img_counter += B

    ZI = torch.cat(all_zi, dim=0)  # [1000, D]
    ZT = torch.cat(all_zt, dim=0)  # [5000, D]
    gt_img_index_of_txt = torch.tensor(gt_img_index_of_txt, dtype=torch.long)
    return ZI, ZT, gt_txt_indices, gt_img_index_of_txt


def recall_at_k(ranks: torch.Tensor, k: int) -> float:
    return (ranks < k).float().mean().item()


def compute_ranks_from_scores(S, gt_txt_indices, gt_img_index_of_txt):
    # image -> text
    ranks_i2t = []
    for i in range(S.shape[0]):
        order = S[i].argsort()[::-1]
        gt = set(gt_txt_indices[i])
        best = min(int((order == g).nonzero()[0]) for g in gt)
        ranks_i2t.append(best)
    ranks_i2t = torch.tensor(ranks_i2t, dtype=torch.float32)

    # text -> image
    ranks_t2i = []
    for j in range(S.shape[1]):
        order = S[:, j].argsort()[::-1]
        gt_img = int(gt_img_index_of_txt[j].item())
        rank = int((order == gt_img).nonzero()[0])
        ranks_t2i.append(rank)
    ranks_t2i = torch.tensor(ranks_t2i, dtype=torch.float32)

    return ranks_i2t, ranks_t2i


@torch.no_grad()
def chunked_bilinear_scores(head: BilinearHead, ZI: torch.Tensor, ZT: torch.Tensor, chunk_i=256, chunk_t=256):
    device = next(head.parameters()).device
    Ni, _ = ZI.shape
    Nt, _ = ZT.shape
    out = torch.empty((Ni, Nt), dtype=torch.float32, device="cpu")

    for i0 in range(0, Ni, chunk_i):
        i1 = min(i0 + chunk_i, Ni)
        zi = ZI[i0:i1].to(device)
        ziW = head.proj(zi)  # [bi, D]
        for j0 in range(0, Nt, chunk_t):
            j1 = min(j0 + chunk_t, Nt)
            zt = ZT[j0:j1].to(device)
            s = (ziW @ zt.t()).detach().float().cpu()
            out[i0:i1, j0:j1] = s
    return out


@torch.no_grad()
def chunked_proj_scores(head: ProjHead, ZI: torch.Tensor, ZT: torch.Tensor, chunk_i=256, chunk_t=256):
    device = next(head.parameters()).device
    Ni, _ = ZI.shape
    Nt, _ = ZT.shape
    out = torch.empty((Ni, Nt), dtype=torch.float32, device="cpu")

    for i0 in range(0, Ni, chunk_i):
        i1 = min(i0 + chunk_i, Ni)
        zi = ZI[i0:i1].to(device)
        zi2 = head.img_proj(zi)
        zi2 = zi2 / zi2.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        for j0 in range(0, Nt, chunk_t):
            j1 = min(j0 + chunk_t, Nt)
            zt = ZT[j0:j1].to(device)
            zt2 = head.txt_proj(zt)
            zt2 = zt2 / zt2.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            s = (zi2 @ zt2.t()).detach().float().cpu()
            out[i0:i1, j0:j1] = s

    return out


@torch.no_grad()
def chunked_qarg_scores(head: QARGScorer, ZI: torch.Tensor, ZT: torch.Tensor, tau: float, chunk_i=256, chunk_t=256):
    """
    Returns score matrix S [Ni, Nt] where higher=better (Image->Text scores).
    We compute logits_i2t for each image chunk against text chunks.
    """
    device = next(head.parameters()).device
    Ni, _ = ZI.shape
    Nt, _ = ZT.shape
    out = torch.empty((Ni, Nt), dtype=torch.float32, device="cpu")

    for i0 in range(0, Ni, chunk_i):
        i1 = min(i0 + chunk_i, Ni)
        zi = ZI[i0:i1].to(device)

        for j0 in range(0, Nt, chunk_t):
            j1 = min(j0 + chunk_t, Nt)
            zt = ZT[j0:j1].to(device)

            # Try common forward signatures:
            # 1) logits_t2i, logits_i2t, aux = head(zi, zt, tau=...)
            # 2) logits = head(zi, zt, tau=...) where logits is i2t
            try:
                out_tuple = head(zi, zt, tau=tau)
            except TypeError:
                out_tuple = head(zi, zt)

            if isinstance(out_tuple, (tuple, list)) and len(out_tuple) >= 2:
                logits_t2i, logits_i2t = out_tuple[0], out_tuple[1]
                s = logits_i2t.detach().float().cpu()  # [bi, bt]
            else:
                s = out_tuple.detach().float().cpu()   # assume i2t

            out[i0:i1, j0:j1] = s

    return out


def write_csv_row(path, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)
    cols = ["seed", "scorer", "i2t_r1", "i2t_r5", "i2t_r10", "t2i_r1", "t2i_r5", "t2i_r10"]
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", type=str, default="clip",
                    choices=["clip", "temp", "bilinear", "proj", "energy", "qarg"])
    ap.add_argument("--ckpt", type=str, default=None, help="Required for temp/bilinear/proj/energy/qarg; ignored for clip.")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--chunk_i", type=int, default=256)
    ap.add_argument("--chunk_t", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", type=str, default=None)

    ap.add_argument("--model", type=str, default="ViT-B-32")
    ap.add_argument("--pretrained", type=str, default="openai")

    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[Device]", device)

    # CLIP backbone
    clip_model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    tokenizer = open_clip.get_tokenizer(args.model)
    clip_model = clip_model.to(device).eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    ds = build_flickr1k(preprocess=preprocess, tokenizer=tokenizer, seed=123)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    ZI, ZT, gt_txt_indices, gt_img_index_of_txt = encode_all(clip_model, dl, device)
    print("[Embeddings]", tuple(ZI.shape), tuple(ZT.shape))

    scorer = args.scorer

    # scores: higher = better (Image->Text score matrix S [Ni, Nt])
    if scorer == "clip":
        S = (ZI @ ZT.t()).numpy()

    else:
        if args.ckpt is None:
            raise ValueError("--ckpt is required for scorer != clip")
        ckpt = torch.load(args.ckpt, map_location="cpu")

        dim = ckpt.get("dim", ZI.shape[1])
        if dim != ZI.shape[1]:
            print(f"[Warn] ckpt dim={dim} but ZI dim={ZI.shape[1]} (using ZI dim)")
            dim = ZI.shape[1]

        if scorer == "temp":
            head = TempHead().to(device).eval()
            head.load_state_dict(ckpt["scorer_state"], strict=True)
            alpha, bias = head.alpha.item(), head.bias.item()
            S = (alpha * (ZI @ ZT.t()) + bias).numpy()

        elif scorer == "bilinear":
            head = BilinearHead(dim=dim).to(device).eval()
            head.load_state_dict(ckpt["scorer_state"], strict=True)
            S = chunked_bilinear_scores(head, ZI, ZT, chunk_i=args.chunk_i, chunk_t=args.chunk_t).numpy()

        elif scorer == "proj":
            head = ProjHead(dim=dim, hidden=ckpt.get("hidden", 512), out_dim=ckpt.get("out_dim", dim)).to(device).eval()
            head.load_state_dict(ckpt["scorer_state"], strict=True)
            S = chunked_proj_scores(head, ZI, ZT, chunk_i=args.chunk_i, chunk_t=args.chunk_t).numpy()

        elif scorer == "energy":
            head = EnergyHead(dim=dim, hidden=ckpt.get("hidden", 1024), dropout=0.0).to(device).eval()
            # energy head is stored separately in your codebase
            head.load_state_dict(ckpt["energy_state"], strict=True)
            E = chunked_energy_matrix(head, ZI, ZT, chunk_i=args.chunk_i, chunk_t=args.chunk_t)
            S = (-E).numpy()

        elif scorer == "qarg":
            # Prefer keys written by train.py; fallback is safe
            hidden = ckpt.get("qarg_hidden", ckpt.get("hidden", 512))
            alpha_gate = ckpt.get("alpha_gate", 0.14)
            tau = ckpt.get("tau", 0.05)

            head = QARGScorer(dim=dim, hidden=hidden, alpha=alpha_gate, dropout=0.0).to(device).eval()
            head.load_state_dict(ckpt["scorer_state"], strict=True)

            # S: image->text scores
            S = chunked_qarg_scores(head, ZI, ZT, tau=float(tau), chunk_i=args.chunk_i, chunk_t=args.chunk_t).numpy()

    ranks_i2t, ranks_t2i = compute_ranks_from_scores(S, gt_txt_indices, gt_img_index_of_txt)

    i2t = (recall_at_k(ranks_i2t, 1), recall_at_k(ranks_i2t, 5), recall_at_k(ranks_i2t, 10))
    t2i = (recall_at_k(ranks_t2i, 1), recall_at_k(ranks_t2i, 5), recall_at_k(ranks_t2i, 10))

    print(f"\n=== Flickr30k 1K Retrieval ({scorer}) ===")
    print("Image->Text  R@1/5/10:", f"{i2t[0]:.4f}", f"{i2t[1]:.4f}", f"{i2t[2]:.4f}")
    print("Text->Image  R@1/5/10:", f"{t2i[0]:.4f}", f"{t2i[1]:.4f}", f"{t2i[2]:.4f}")

    if args.out_csv:
        write_csv_row(args.out_csv, {
            "seed": args.seed,
            "scorer": scorer,
            "i2t_r1": f"{i2t[0]:.6f}",
            "i2t_r5": f"{i2t[1]:.6f}",
            "i2t_r10": f"{i2t[2]:.6f}",
            "t2i_r1": f"{t2i[0]:.6f}",
            "t2i_r5": f"{t2i[1]:.6f}",
            "t2i_r10": f"{t2i[2]:.6f}",
        })
        print("[Saved row ->]", args.out_csv)


if __name__ == "__main__":
    main()