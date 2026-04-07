# src/train.py
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import open_clip

from models import EnergyHead, TempHead, BilinearHead, ProjHead, QARGScorer
from losses import nce_energy_loss, curvature_regularizer
from utils import set_seed, ensure_dir


def nce_sim_loss(S: torch.Tensor, tau: float):
    logits = S / tau
    labels = torch.arange(S.size(0), device=S.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_i2t + loss_t2i)


def distill_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float):
    p_t = F.softmax(teacher_logits / T, dim=-1)
    log_p_s = F.log_softmax(student_logits / T, dim=-1)
    kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)
    return kl


def _unpack_batch(batch):
    """
    Support both:
      - tuple/list: (images, toks)
      - dict: {"image": images, "text": toks} or {"images":..., "toks":...}
    """
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]
    if isinstance(batch, dict):
        if "image" in batch and "text" in batch:
            return batch["image"], batch["text"]
        if "images" in batch and "toks" in batch:
            return batch["images"], batch["toks"]
    raise TypeError(f"Unsupported batch type from DataLoader: {type(batch)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="flickr30k",
                    choices=["flickr30k", "coco_karpathy", "coco2014_caps"])
    ap.add_argument("--coco_root", type=str, default=r"E:\rmem\data\COCO")
    ap.add_argument("--split_train", type=str, default="train")
    ap.add_argument("--split_val", type=str, default="validation")

    ap.add_argument("--model", type=str, default="ViT-B-32")
    ap.add_argument("--pretrained", type=str, default="openai")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--data_frac", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--tau", type=float, default=0.07)

    ap.add_argument("--lam_curv", type=float, default=0.1)
    ap.add_argument("--sigma", type=float, default=0.03)

    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="runs/rmem_flickr")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=1)

    ap.add_argument("--train_ratio", type=float, default=0.9)
    ap.add_argument("--split_cache_dir", type=str, default="runs/split_cache")

    ap.add_argument("--scorer", type=str, default="energy",
                    choices=["energy", "temp", "bilinear", "proj", "qarg"])

    ap.add_argument("--proj_hidden", type=int, default=512)
    ap.add_argument("--proj_out_dim", type=int, default=512)

    ap.add_argument("--energy_hidden", type=int, default=1024)
    ap.add_argument("--energy_dropout", type=float, default=0.1)

    ap.add_argument("--use_hardneg", action="store_true")
    ap.add_argument("--queue_size", type=int, default=4096)
    ap.add_argument("--hard_k", type=int, default=64)
    ap.add_argument("--lam_hard", type=float, default=0.5)
    ap.add_argument("--hard_margin", type=float, default=0.2)

    ap.add_argument("--qarg_hidden", type=int, default=512)
    ap.add_argument("--alpha_gate", type=float, default=0.2)
    ap.add_argument("--qarg_mode", type=str, default="full",
                    choices=["full", "t_only", "i_only", "no_gate", "linear_gate"])
    ap.add_argument("--distill_w", type=float, default=0.5)
    ap.add_argument("--distill_w_i2t", type=float, default=None)
    ap.add_argument("--distill_w_t2i", type=float, default=None)
    ap.add_argument("--distill_T", type=float, default=2.0)
    ap.add_argument("--gate_w", type=float, default=0.1)

    args = ap.parse_args()

    args.grad_accum = max(1, int(args.grad_accum))
    if args.distill_w_i2t is None:
        args.distill_w_i2t = float(args.distill_w)
    if args.distill_w_t2i is None:
        args.distill_w_t2i = float(args.distill_w)

    set_seed(args.seed)
    ensure_dir(args.out)

    if not os.path.isabs(args.split_cache_dir):
        args.split_cache_dir = os.path.abspath(args.split_cache_dir)
    os.makedirs(args.split_cache_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[Device]", device)
    print("[Scorer]", args.scorer)
    print("[GradAccum]", args.grad_accum)

    clip_model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    tokenizer = open_clip.get_tokenizer(args.model)

    clip_model = clip_model.to(device).eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        dim = clip_model.encode_image(dummy).shape[-1]
    print("[Embed dim]", dim)

    # scorer head
    if args.scorer == "energy":
        scorer = EnergyHead(dim=dim, hidden=args.energy_hidden, dropout=args.energy_dropout).to(device)
        opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=0.05)
    elif args.scorer == "temp":
        scorer = TempHead().to(device)
        opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=0.0)
        args.lam_curv = 0.0
        args.use_hardneg = False
        args.lam_hard = 0.0
    elif args.scorer == "bilinear":
        scorer = BilinearHead(dim=dim).to(device)
        opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=0.05)
        args.lam_curv = 0.0
        args.use_hardneg = False
        args.lam_hard = 0.0
    elif args.scorer == "proj":
        scorer = ProjHead(dim=dim, hidden=args.proj_hidden, out_dim=args.proj_out_dim, dropout=0.0).to(device)
        opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=0.05)
        args.lam_curv = 0.0
        args.use_hardneg = False
        args.lam_hard = 0.0
    elif args.scorer == "qarg":
        scorer = QARGScorer(dim=dim, hidden=args.qarg_hidden, alpha=args.alpha_gate, dropout=0.0, mode=args.qarg_mode).to(device)
        opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=0.05)
        args.lam_curv = 0.0
        args.use_hardneg = False
        args.lam_hard = 0.0
    else:
        raise ValueError(f"Unknown scorer: {args.scorer}")

    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)

    # dataset
    if args.dataset == "flickr30k":
        from data_flickr import build_flickr30k
        ds_train = build_flickr30k(split=args.split_train, preprocess=preprocess, tokenizer=tokenizer, seed=args.seed)
        ds_val = build_flickr30k(split=args.split_val, preprocess=preprocess, tokenizer=tokenizer, seed=args.seed)
    elif args.dataset == "coco_karpathy":
        from data_coco_karpathy import build_coco_karpathy
        ds_train = build_coco_karpathy(split=args.split_train, preprocess=preprocess, tokenizer=tokenizer, coco_root=args.coco_root)
        ds_val = build_coco_karpathy(split=args.split_val, preprocess=preprocess, tokenizer=tokenizer, coco_root=args.coco_root)
    elif args.dataset == "coco2014_caps":
        from data_coco2014_caps import build_coco2014_caps
        ds_train = build_coco2014_caps(split=args.split_train, preprocess=preprocess, tokenizer=tokenizer, coco_root=args.coco_root)
        ds_val = build_coco2014_caps(split=args.split_val, preprocess=preprocess, tokenizer=tokenizer, coco_root=args.coco_root)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # data_frac
    if args.data_frac is not None and float(args.data_frac) < 1.0:
        frac = max(0.0, min(1.0, float(args.data_frac)))
        n_total = len(ds_train)
        n_use = max(1, int(round(n_total * frac)))
        g = torch.Generator()
        g.manual_seed(int(args.seed))
        perm = torch.randperm(n_total, generator=g).tolist()
        sel = perm[:n_use]
        from torch.utils.data import Subset
        ds_train = Subset(ds_train, sel)
        print(f"[DataFrac] Using {n_use}/{n_total} ({frac:.2f}) training samples")

    dl = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # hardneg queue for energy
    queue_size = int(args.queue_size)
    txt_queue = torch.empty((queue_size, dim), dtype=torch.float32, device=device)
    q_ptr = 0
    q_filled = 0

    def enqueue_text(z_new: torch.Tensor):
        nonlocal q_ptr, q_filled, txt_queue
        bsz = z_new.size(0)
        if bsz >= queue_size:
            txt_queue[:] = z_new[-queue_size:]
            q_ptr = 0
            q_filled = queue_size
            return
        end = q_ptr + bsz
        if end <= queue_size:
            txt_queue[q_ptr:end] = z_new
        else:
            first = queue_size - q_ptr
            txt_queue[q_ptr:] = z_new[:first]
            txt_queue[:end - queue_size] = z_new[first:]
        q_ptr = end % queue_size
        q_filled = min(queue_size, q_filled + bsz)

    for ep in range(1, args.epochs + 1):
        scorer.train()
        pbar = tqdm(dl, desc=f"Epoch {ep}/{args.epochs}")

        opt.zero_grad(set_to_none=True)

        for it, batch in enumerate(pbar, start=1):
            images, toks = _unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            toks = toks.to(device, non_blocking=True)

            with torch.no_grad():
                zi = clip_model.encode_image(images)
                zt = clip_model.encode_text(toks)
                zi = zi / zi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                zt = zt / zt.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            loss = torch.tensor(0.0, device=device)

            if args.scorer == "energy":
                E_pos = scorer(zi, zt)
                zt_all = zt
                if args.use_hardneg and q_filled > 0:
                    zt_all = torch.cat([zt, txt_queue[:q_filled].detach()], dim=0)

                loss_nce = nce_energy_loss(
                    scorer, zi, zt, zt_all,
                    hard_k=args.hard_k,
                    lam_hard=args.lam_hard,
                    margin=args.hard_margin
                )
                loss = loss + loss_nce

                if args.lam_curv > 0:
                    loss_curv = curvature_regularizer(scorer, zi, zt, sigma=args.sigma)
                    loss = loss + args.lam_curv * loss_curv

                if args.use_hardneg:
                    enqueue_text(zt.detach())

            elif args.scorer == "temp":
                S = (zi @ zt.t())
                loss = loss + nce_sim_loss(S, tau=args.tau)

            elif args.scorer == "bilinear":
                ziW = scorer.proj(zi)
                S = ziW @ zt.t()
                loss = loss + nce_sim_loss(S, tau=args.tau)

            elif args.scorer == "proj":
                zi2 = scorer.img_proj(zi)
                zt2 = scorer.txt_proj(zt)
                zi2 = zi2 / zi2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                zt2 = zt2 / zt2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                S = zi2 @ zt2.t()
                loss = loss + nce_sim_loss(S, tau=args.tau)

            elif args.scorer == "qarg":
                with torch.no_grad():
                    teacher = (zi @ zt.t()) / args.tau

                logits_t2i, logits_i2t, gate_reg = scorer(zi, zt, tau=args.tau)

                loss_distill = (
                    args.distill_w_i2t * distill_kl(logits_i2t, teacher, T=args.distill_T)
                    + args.distill_w_t2i * distill_kl(logits_t2i, teacher.t(), T=args.distill_T)
                )

                labels = torch.arange(logits_i2t.size(0), device=device)
                loss_nce = 0.5 * (F.cross_entropy(logits_i2t, labels) + F.cross_entropy(logits_t2i, labels))

                loss = loss + loss_nce + loss_distill + args.gate_w * gate_reg

            loss = loss / args.grad_accum
            scaler.scale(loss).backward()

            if it % args.grad_accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            pbar.set_postfix(loss=float(loss.detach().cpu()) * args.grad_accum)

        ckpt = {
            "epoch": ep,
            "args": vars(args),
            "dim": dim,
            "clip_model": args.model,
            "clip_pretrained": args.pretrained,
            "scorer": args.scorer,
        }

        if args.scorer == "energy":
            ckpt["energy_state"] = scorer.state_dict()
            ckpt["hidden"] = args.energy_hidden
        else:
            ckpt["scorer_state"] = scorer.state_dict()
            if args.scorer == "proj":
                ckpt["hidden"] = args.proj_hidden
                ckpt["out_dim"] = args.proj_out_dim
            if args.scorer == "qarg":
                ckpt["qarg_hidden"] = args.qarg_hidden
                ckpt["alpha_gate"] = args.alpha_gate
                ckpt["qarg_mode"] = args.qarg_mode

        ckpt_path = os.path.join(args.out, f"ckpt_ep{ep}.pt")
        torch.save(ckpt, ckpt_path)
        print("[Saved]", ckpt_path)

    print("Training done. Out:", args.out)


if __name__ == "__main__":
    main()