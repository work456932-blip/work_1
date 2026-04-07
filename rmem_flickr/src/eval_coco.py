# src/eval_coco5k.py
import os
import csv
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import open_clip
from datasets import load_dataset
from PIL import Image

from models import EnergyHead, BilinearHead, ProjHead, TempHead, QARGScorer
from utils import chunked_energy_matrix


def _resolve_coco_image_root(coco_root: str) -> str:
    """
    Supports:
      - coco_root = E:\\rmem\\data\\COCO            (expects images under coco_root\\images\\train2014)
      - coco_root = E:\\rmem\\data\\COCO\\images   (expects images under coco_root\\train2014)
    """
    coco_root = os.path.normpath(coco_root)

    if os.path.isdir(os.path.join(coco_root, "train2014")) or os.path.isdir(os.path.join(coco_root, "val2014")):
        return coco_root

    cand = os.path.join(coco_root, "images")
    if os.path.isdir(os.path.join(cand, "train2014")) or os.path.isdir(os.path.join(cand, "val2014")):
        return cand

    return coco_root


def _pick_5_captions(ex: dict):
    """
    coco-karpathy field 'sentences' is usually list[dict(raw=...)] (len=5).
    This returns exactly 5 captions as strings (best-effort).
    """
    s = ex.get("sentences", None)
    caps = []

    if isinstance(s, list):
        for v in s:
            if isinstance(v, dict) and "raw" in v:
                caps.append(v["raw"])
            elif isinstance(v, str):
                caps.append(v)
            else:
                caps.append(str(v))
    elif isinstance(s, dict):
        caps.append(s.get("raw", str(s)))
    elif isinstance(s, str):
        caps.append(s)

    # ensure length = 5
    if len(caps) == 0:
        caps = [""] * 5
    if len(caps) < 5:
        caps = caps + [caps[-1]] * (5 - len(caps))
    if len(caps) > 5:
        caps = caps[:5]
    return caps


def _img_path_from_karpathy(ex: dict, image_root: str) -> str:
    # ex['filepath'] is often 'train2014'/'val2014' OR 'train2014/xxx.jpg' depending on variant
    fp = ex.get("filepath", "")
    fn = ex.get("filename", None)

    # if filepath already includes the filename
    if isinstance(fp, str) and (fp.endswith(".jpg") or fp.endswith(".png")):
        rel = fp.replace("/", os.sep)
        return os.path.join(image_root, rel)

    # normal case: folder + filename
    if fn is None:
        raise KeyError("Example missing 'filename' and filepath is not a file path.")
    folder = fp if fp in ["train2014", "val2014"] else ("train2014" if "train2014" in fn else "val2014")
    return os.path.join(image_root, folder, fn)


class CocoKarpathy5k(Dataset):
    """
    COCO5k retrieval = Karpathy test split (5k images), each with 5 GT captions.
    Returns per-sample: (image_tensor, tok5[5,77])
    Collate will flatten toks into [B*5,77] to match downstream evaluator.
    """
    def __init__(self, preprocess, tokenizer, coco_root: str):
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.image_root = _resolve_coco_image_root(coco_root)

        ds = load_dataset("yerevann/coco-karpathy", split="test")
        self.ds = ds
        print(f"[COCO-Karpathy-5K] split=test n={len(ds)} cols={ds.column_names}")
        print(f"[COCO image root] {self.image_root}")

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[int(idx)]
        img_path = _img_path_from_karpathy(ex, self.image_root)
        if not os.path.exists(img_path):
            raise FileNotFoundError(
                f"COCO image not found:\n  {img_path}\nResolved image_root={self.image_root}\n"
                f"Tip: pass --coco_root to a folder that contains images\\train2014 and images\\val2014."
            )

        img = Image.open(img_path).convert("RGB")
        image = self.preprocess(img)

        caps = _pick_5_captions(ex)  # list of 5 strings
        toks = self.tokenizer(caps)  # [5, 77] for open_clip
        return image, toks


def collate_coco5k(batch):
    # batch: list[(image[3,224,224], toks[5,77])]
    images = torch.stack([b[0] for b in batch], dim=0)            # [B,3,224,224]
    toks5 = torch.stack([b[1] for b in batch], dim=0)             # [B,5,77]
    B = toks5.size(0)
    toks = toks5.view(B * 5, toks5.size(-1))                      # [B*5,77]
    cap_per_img = 5
    return images, toks, cap_per_img


@torch.no_grad()
def encode_all(clip_model, dl, device):
    all_img = []
    all_txt = []
    gt_txt_indices = []
    gt_img_index_of_txt = []

    img_idx = 0
    txt_idx = 0

    for batch in tqdm(dl, desc="encode"):
        images, toks, cap_per_img = batch
        images = images.to(device, non_blocking=True)
        toks = toks.to(device, non_blocking=True)

        zi = clip_model.encode_image(images)
        zt = clip_model.encode_text(toks)

        zi = zi / zi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        zt = zt / zt.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        zi = zi.detach().cpu()
        zt = zt.detach().cpu()

        b = zi.size(0)
        all_img.append(zi)
        all_txt.append(zt)

        for _ in range(b):
            gt_txt_indices.append(list(range(txt_idx, txt_idx + cap_per_img)))
            gt_img_index_of_txt.extend([img_idx] * cap_per_img)
            img_idx += 1
            txt_idx += cap_per_img

    ZI = torch.cat(all_img, dim=0)
    ZT = torch.cat(all_txt, dim=0)
    gt_img_index_of_txt = torch.tensor(gt_img_index_of_txt, dtype=torch.long)
    return ZI, ZT, gt_txt_indices, gt_img_index_of_txt


def chunked_bilinear_scores(head: BilinearHead, ZI: torch.Tensor, ZT: torch.Tensor, chunk_i: int, chunk_t: int):
    ZI = ZI.cpu()
    ZT = ZT.cpu()
    N_i = ZI.size(0)
    N_t = ZT.size(0)
    out = torch.empty((N_i, N_t), dtype=torch.float32)

    dev = next(head.parameters()).device

    for i0 in range(0, N_i, chunk_i):
        i1 = min(N_i, i0 + chunk_i)
        zi = ZI[i0:i1].to(dev)
        ziW = head.proj(zi).detach().cpu()

        for t0 in range(0, N_t, chunk_t):
            t1 = min(N_t, t0 + chunk_t)
            zt = ZT[t0:t1]
            out[i0:i1, t0:t1] = ziW @ zt.t()

    return out


def chunked_proj_scores(head: ProjHead, ZI: torch.Tensor, ZT: torch.Tensor, chunk_i: int, chunk_t: int):
    ZI = ZI.cpu()
    ZT = ZT.cpu()
    N_i = ZI.size(0)
    N_t = ZT.size(0)
    out = torch.empty((N_i, N_t), dtype=torch.float32)

    dev = next(head.parameters()).device

    for i0 in range(0, N_i, chunk_i):
        i1 = min(N_i, i0 + chunk_i)
        zi = ZI[i0:i1].to(dev)
        zi2 = head.img_proj(zi)
        zi2 = zi2 / zi2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        zi2 = zi2.detach().cpu()

        for t0 in range(0, N_t, chunk_t):
            t1 = min(N_t, t0 + chunk_t)
            zt = ZT[t0:t1].to(dev)
            zt2 = head.txt_proj(zt)
            zt2 = zt2 / zt2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            zt2 = zt2.detach().cpu()
            out[i0:i1, t0:t1] = zi2 @ zt2.t()

    return out


def compute_ranks_from_scores(S_img2txt: np.ndarray, gt_txt_indices, gt_img_index_of_txt: np.ndarray):
    N_img, N_txt = S_img2txt.shape

    i2t_ranks = np.empty((N_img,), dtype=np.int32)
    for i in range(N_img):
        scores = S_img2txt[i]
        inds = np.argsort(-scores)
        gt = gt_txt_indices[i]
        best = N_txt
        for j in gt:
            r = np.where(inds == j)[0][0]
            if r < best:
                best = r
        i2t_ranks[i] = best

    S_txt2img = S_img2txt.T
    t2i_ranks = np.empty((N_txt,), dtype=np.int32)
    for t in range(N_txt):
        scores = S_txt2img[t]
        inds = np.argsort(-scores)
        gt_img = gt_img_index_of_txt[t]
        t2i_ranks[t] = np.where(inds == gt_img)[0][0]

    return i2t_ranks, t2i_ranks


def recall_at_k_from_ranks(ranks: np.ndarray, ks=(1, 5, 10)):
    ranks = np.asarray(ranks)
    return [float(np.mean(ranks < k)) for k in ks]


def write_csv_row(path, row, extra_cols=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)

    cols = [
        "dataset", "split", "seed", "scorer",
        "i2t_r1", "i2t_r5", "i2t_r10",
        "t2i_r1", "t2i_r5", "t2i_r10",
        "model", "pretrained", "ckpt",
    ]
    if extra_cols:
        cols += extra_cols

    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", type=str, default="clip",
                    choices=["clip", "temp", "bilinear", "proj", "energy", "qarg"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--out_csv", type=str, default="runs/COCO/main_coco5k.csv")

    ap.add_argument("--model", type=str, default="ViT-B-32")
    ap.add_argument("--pretrained", type=str, default="openai")
    ap.add_argument("--tau", type=float, default=0.07)

    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--coco_root", type=str, default=r"E:\rmem\data\COCO")

    ap.add_argument("--chunk_i", type=int, default=512)
    ap.add_argument("--chunk_t", type=int, default=1024)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[Device]", device)

    # CLIP + preprocess/tokenizer
    clip_model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    tokenizer = open_clip.get_tokenizer(args.model)

    # dataset: ALWAYS Karpathy test 5k
    ds = CocoKarpathy5k(preprocess=preprocess, tokenizer=tokenizer, coco_root=args.coco_root)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_coco5k,
    )

    clip_model = clip_model.to(device).eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    ZI, ZT, gt_txt_indices, gt_img_index_of_txt = encode_all(clip_model, dl, device)
    print("[Embeddings]", tuple(ZI.shape), tuple(ZT.shape))

    scorer = args.scorer

    # scores: higher=better
    if scorer == "clip":
        S = (ZI @ ZT.t()).numpy()
        ckpt_path = ""
    else:
        if args.ckpt is None:
            raise ValueError("--ckpt is required for scorer != clip")
        ckpt = torch.load(args.ckpt, map_location="cpu")
        ckpt_path = args.ckpt
        dim = ckpt.get("dim", ZI.shape[1])

        if scorer == "temp":
            head = TempHead().to(device).eval()
            head.load_state_dict(ckpt["scorer_state"])
            alpha, bias = head.alpha.item(), head.bias.item()
            S = (alpha * (ZI @ ZT.t()) + bias).numpy()

        elif scorer == "bilinear":
            head = BilinearHead(dim=dim).to(device).eval()
            head.load_state_dict(ckpt["scorer_state"])
            S = chunked_bilinear_scores(head, ZI, ZT, chunk_i=args.chunk_i, chunk_t=args.chunk_t).numpy()

        elif scorer == "proj":
            head = ProjHead(
                dim=dim,
                hidden=ckpt.get("hidden", 512),
                out_dim=ckpt.get("out_dim", dim),
                dropout=0.0,
            ).to(device).eval()
            head.load_state_dict(ckpt["scorer_state"])
            S = chunked_proj_scores(head, ZI, ZT, chunk_i=args.chunk_i, chunk_t=args.chunk_t).numpy()

        elif scorer == "energy":
            head = EnergyHead(dim=dim, hidden=ckpt.get("hidden", 1024), dropout=0.0).to(device).eval()
            # energy checkpoints store energy_state
            head.load_state_dict(ckpt["energy_state"])
            E = chunked_energy_matrix(head, ZI, ZT, chunk_i=args.chunk_i, chunk_t=args.chunk_t)
            S = (-E).numpy()

        elif scorer == "qarg":
            head = QARGScorer(
                dim=dim,
                hidden=ckpt.get("qarg_hidden", 512),
                alpha=ckpt.get("alpha_gate", 0.2),
                dropout=0.0,
                mode=ckpt.get("qarg_mode", "full"),
            ).to(device).eval()
            head.load_state_dict(ckpt["scorer_state"])

            ZI_d = ZI.to(device)
            ZT_d = ZT.to(device)
            _, logits_i2t, _ = head(ZI_d, ZT_d, tau=args.tau)
            S = logits_i2t.detach().float().cpu().numpy()

        else:
            raise ValueError(f"Unknown scorer: {scorer}")

    i2t_ranks, t2i_ranks = compute_ranks_from_scores(S, gt_txt_indices, gt_img_index_of_txt.numpy())
    i2t = recall_at_k_from_ranks(i2t_ranks, ks=(1, 5, 10))
    t2i = recall_at_k_from_ranks(t2i_ranks, ks=(1, 5, 10))

    print(f"\n=== COCO-Karpathy test 5K Retrieval ({scorer}) ===")
    print("Image->Text  R@1/5/10:", f"{i2t[0]:.4f}", f"{i2t[1]:.4f}", f"{i2t[2]:.4f}")
    print("Text->Image  R@1/5/10:", f"{t2i[0]:.4f}", f"{t2i[1]:.4f}", f"{t2i[2]:.4f}")

    row = {
        "dataset": "coco_karpathy_5k",
        "split": "test",
        "seed": args.seed,
        "scorer": scorer,
        "i2t_r1": f"{i2t[0]:.6f}",
        "i2t_r5": f"{i2t[1]:.6f}",
        "i2t_r10": f"{i2t[2]:.6f}",
        "t2i_r1": f"{t2i[0]:.6f}",
        "t2i_r5": f"{t2i[1]:.6f}",
        "t2i_r10": f"{t2i[2]:.6f}",
        "model": args.model,
        "pretrained": args.pretrained,
        "ckpt": ckpt_path,
    }
    write_csv_row(args.out_csv, row)


if __name__ == "__main__":
    main()