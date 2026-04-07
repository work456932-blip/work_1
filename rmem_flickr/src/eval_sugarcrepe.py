# src/eval_sugarcrepe.py
import os
import csv
import json
import argparse
from typing import Any, Dict, List, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import open_clip

# Your project heads
from models import EnergyHead, TempHead, BilinearHead, ProjHead


# -----------------------
# QARG head (matches gate_t/gate_i checkpoints with last layer index = 3)
# -----------------------
class QARGHead(torch.nn.Module):
    """
    Matches ckpt keys like:
      gate_t.0.weight/bias, gate_t.3.weight/bias
      gate_i.0.weight/bias, gate_i.3.weight/bias

    We insert a Dropout(p=0.0) as a placeholder so the final Linear is index 3.
    """
    def __init__(self, dim: int, hidden: Optional[int] = None):
        super().__init__()
        h = int(hidden) if hidden is not None else dim

        self.gate_t = torch.nn.Sequential(
            torch.nn.Linear(dim, h),          # 0
            torch.nn.ReLU(inplace=True),      # 1
            torch.nn.Dropout(p=0.0),          # 2 (placeholder)
            torch.nn.Linear(h, dim),          # 3
        )
        self.gate_i = torch.nn.Sequential(
            torch.nn.Linear(dim, h),          # 0
            torch.nn.ReLU(inplace=True),      # 1
            torch.nn.Dropout(p=0.0),          # 2
            torch.nn.Linear(h, dim),          # 3
        )

    def forward(self, zi: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
        gt = torch.sigmoid(self.gate_t(zt))
        gi = torch.sigmoid(self.gate_i(zi))
        zi2 = zi * gi
        zt2 = zt * gt
        return (zi2 * zt2).sum(dim=-1)


# -----------------------
# Robust example detection / flattening
# -----------------------
def _looks_like_example(d: Dict[str, Any]) -> bool:
    if not isinstance(d, dict):
        return False

    # IMPORTANT: SugarCrepe files use "filename"
    has_img = any(k in d for k in [
        "filename", "image", "file_name", "image_file", "image_path",
        "image_id", "img", "img_id"
    ])

    has_pos = any(k in d for k in [
        "caption", "positive_caption", "pos_caption", "pos", "caption0", "caption_0"
    ])
    has_neg = any(k in d for k in [
        "negative_caption", "neg_caption", "neg", "counterfactual_caption", "caption1", "caption_1"
    ])
    return has_img and (has_pos or has_neg)


def _load_json_any(path: str) -> Any:
    if path.lower().endswith(".jsonl"):
        arr = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    arr.append(json.loads(line))
        return arr
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _flatten_to_examples(obj: Any, depth_limit: int = 30) -> List[Dict[str, Any]]:
    """
    Turn arbitrary JSON into List[dict examples].

    Handles:
      - list[dict]
      - dict containing list[dict] somewhere
      - dict whose values are dict examples  (YOUR CASE: {"0":{...},"1":{...},...})
      - columnar dict: {filename:[...], caption:[...], negative_caption:[...]} (or variants)
    """
    out: List[Dict[str, Any]] = []

    # columnar dict -> row dicts
    def try_columnar(d: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        if not isinstance(d, dict):
            return None

        img_keys = ["filename", "file_name", "image", "image_path", "image_file", "img", "image_id"]
        pos_keys = ["caption", "positive_caption", "pos_caption", "pos", "caption0", "caption_0", "text", "texts"]
        neg_keys = ["negative_caption", "neg_caption", "neg", "counterfactual_caption", "caption1", "caption_1"]

        def first_list(keys):
            for k in keys:
                if k in d and isinstance(d[k], list) and len(d[k]) > 0:
                    return k
            return None

        k_img = first_list(img_keys)
        k_pos = first_list(pos_keys)
        k_neg = first_list(neg_keys)

        if k_img is None or k_pos is None or k_neg is None:
            return None

        n = min(len(d[k_img]), len(d[k_pos]), len(d[k_neg]))
        if n == 0:
            return None

        rows = []
        for i in range(n):
            rows.append({
                "filename": d[k_img][i],
                "caption": d[k_pos][i],
                "negative_caption": d[k_neg][i],
            })
        return rows

    def visit(x: Any, depth: int):
        nonlocal out
        if depth > depth_limit:
            return

        if isinstance(x, list):
            for it in x:
                if isinstance(it, dict) and _looks_like_example(it):
                    out.append(it)
                else:
                    visit(it, depth + 1)
            return

        if isinstance(x, dict):
            # columnar
            col = try_columnar(x)
            if col is not None and len(col) > 0:
                out.extend(col)
                return

            # dict itself is one example
            if _looks_like_example(x):
                out.append(x)
                return

            # IMPORTANT: dict values are examples (your add_att.json case)
            vals = list(x.values())
            if len(vals) > 0 and all(isinstance(v, dict) for v in vals):
                ex_vals = [v for v in vals if _looks_like_example(v)]
                if len(ex_vals) > 0:
                    out.extend(ex_vals)
                    return

            # keep searching
            for v in x.values():
                visit(v, depth + 1)
            return

    visit(obj, 0)
    return out


# -----------------------
# Dataset
# -----------------------
class SugarCrepePairs(Dataset):
    """
    Supports:
      (A) data_root/test.json or sugarcrepe_test.json (json/jsonl)
      (B) data_root/*.json  (7 files) where each file is:
            dict {"0": {...}, "1": {...}, ...}
         and each inner dict uses keys:
            filename, caption, negative_caption
    """
    def __init__(self, data_root: str, coco_image_root: str, split: str = "test"):
        super().__init__()
        self.data_root = data_root
        self.coco_image_root = coco_image_root
        self.items: List[Dict[str, Any]] = []

        # split file candidates
        cand = [
            os.path.join(data_root, f"{split}.json"),
            os.path.join(data_root, f"sugarcrepe_{split}.json"),
            os.path.join(data_root, f"{split}.jsonl"),
            os.path.join(data_root, f"sugarcrepe_{split}.jsonl"),
        ]
        for p in cand:
            if os.path.exists(p):
                obj = _load_json_any(p)
                exs = _flatten_to_examples(obj)
                if len(exs) == 0:
                    raise ValueError(f"Found split file but cannot parse examples: {p}")
                for ex in exs:
                    ex = dict(ex)
                    ex.setdefault("category", ex.get("type", "all"))
                    self.items.append(ex)
                return

        # fallback: load all json/jsonl under data_root
        if not os.path.isdir(data_root):
            raise FileNotFoundError(f"data_root not found: {data_root}")

        files = []
        for fn in os.listdir(data_root):
            if fn.lower().endswith(".json") or fn.lower().endswith(".jsonl"):
                files.append(os.path.join(data_root, fn))
        files = sorted(files)

        if len(files) == 0:
            raise FileNotFoundError(
                f"Cannot find SugarCrepe files under {data_root}. Tried: {cand}"
            )

        for fp in files:
            cat = os.path.splitext(os.path.basename(fp))[0]
            obj = _load_json_any(fp)
            exs = _flatten_to_examples(obj)
            if len(exs) == 0:
                raise ValueError(f"Cannot extract examples from: {fp}")
            for ex in exs:
                ex = dict(ex)
                ex.setdefault("category", ex.get("type", cat) or cat)
                self.items.append(ex)

        if len(self.items) == 0:
            raise ValueError("Loaded 0 examples.")

    def __len__(self):
        return len(self.items)

    def _resolve_image_path(self, ex: Dict[str, Any]) -> str:
        # IMPORTANT: prefer "filename"
        img = ex.get("filename", ex.get("image", ex.get("file_name", ex.get("image_file", ex.get("image_path", ex.get("img"))))))
        img_id = ex.get("image_id", ex.get("img_id"))

        if img is None and img_id is not None:
            try:
                iid = int(img_id)
                img = f"{iid:012d}.jpg"
            except Exception:
                img = str(img_id)

        if img is None:
            raise KeyError(f"Cannot find image field in example keys={sorted(list(ex.keys()))[:50]}")

        img = str(img)
        if os.path.isabs(img) and os.path.exists(img):
            return img

        base = os.path.basename(img)
        return os.path.join(self.coco_image_root, base)

    def _resolve_captions(self, ex: Dict[str, Any]) -> Tuple[str, str]:
        pos = ex.get("caption", ex.get("positive_caption", ex.get("pos_caption", ex.get("pos", ex.get("caption0", ex.get("caption_0"))))))
        neg = ex.get("negative_caption", ex.get("neg_caption", ex.get("neg", ex.get("counterfactual_caption", ex.get("caption1", ex.get("caption_1"))))))

        if pos is None or neg is None:
            raise KeyError(f"Cannot find pos/neg captions in keys={sorted(list(ex.keys()))[:60]}")
        return str(pos), str(neg)

    def __getitem__(self, idx: int):
        ex = self.items[idx]
        img_path = self._resolve_image_path(ex)
        pos, neg = self._resolve_captions(ex)
        cat = ex.get("category", "all")
        return img_path, pos, neg, cat


def collate_fn(batch):
    img_paths, pos_caps, neg_caps, cats = zip(*batch)
    return list(img_paths), list(pos_caps), list(neg_caps), list(cats)


# -----------------------
# CLIP utils
# -----------------------
def build_clip(device: torch.device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device=device
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    return model, preprocess, tokenizer


@torch.no_grad()
def encode_images(model, preprocess, image_paths: List[str], device):
    imgs = []
    for p in image_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Image not found: {p}")
        im = Image.open(p).convert("RGB")
        imgs.append(preprocess(im))
    x = torch.stack(imgs, dim=0).to(device)
    zi = model.encode_image(x)
    zi = zi / zi.norm(dim=-1, keepdim=True)
    return zi


@torch.no_grad()
def encode_texts(model, tokenizer, texts: List[str], device):
    toks = tokenizer(texts).to(device)
    zt = model.encode_text(toks)
    zt = zt / zt.norm(dim=-1, keepdim=True)
    return zt


# -----------------------
# Head loading
# -----------------------
def load_head_from_ckpt(args, device, embed_dim: int):
    ckpt = torch.load(args.ckpt, map_location="cpu")

    scorer = args.scorer

    # keep dims consistent with CLIP
    dim = ckpt.get("dim", embed_dim) if isinstance(ckpt, dict) else embed_dim
    if dim != embed_dim:
        dim = embed_dim

    # ---- ENERGY: your checkpoint uses energy_state ----
    if scorer == "energy":
        if not isinstance(ckpt, dict) or "energy_state" not in ckpt:
            raise KeyError(f"Energy checkpoint must contain 'energy_state'. Keys={list(ckpt.keys())[:50] if isinstance(ckpt,dict) else type(ckpt)}")
        state = ckpt["energy_state"]
        head = EnergyHead(dim=dim, hidden=ckpt.get("hidden", 512) if isinstance(ckpt, dict) else 512).to(device).eval()
        head.load_state_dict(state, strict=True)
        return head, ckpt

    # ---- Others: default use scorer_state ----
    if not isinstance(ckpt, dict) or "scorer_state" not in ckpt:
        raise KeyError(f"Checkpoint missing 'scorer_state' for scorer={scorer}. Keys={list(ckpt.keys())[:50] if isinstance(ckpt,dict) else type(ckpt)}")

    state = ckpt["scorer_state"]

    if scorer == "bilinear":
        head = BilinearHead(dim=dim).to(device).eval()
        head.load_state_dict(state, strict=True)
        return head, ckpt

    if scorer == "qarg":
        # gated qarg
        if ("gate_t.0.weight" in state) or ("gate_i.0.weight" in state):
            head = QARGHead(dim=dim, hidden=ckpt.get("hidden", None)).to(device).eval()
            head.load_state_dict(state, strict=True)
            return head, ckpt
        # fallback
        head = BilinearHead(dim=dim).to(device).eval()
        head.load_state_dict(state, strict=True)
        return head, ckpt

    if scorer == "temp":
        head = TempHead().to(device).eval()
        head.load_state_dict(state, strict=True)
        return head, ckpt

    if scorer == "proj":
        head = ProjHead(
            dim=dim,
            hidden=ckpt.get("hidden", 512),
            out_dim=ckpt.get("out_dim", dim),
        ).to(device).eval()
        head.load_state_dict(state, strict=True)
        return head, ckpt

    raise ValueError(f"Unknown scorer: {scorer}")


@torch.no_grad()
def score_pairs(args, head, zi, zt_pos, zt_neg) -> Tuple[torch.Tensor, torch.Tensor]:
    scorer = args.scorer

    if scorer == "clip":
        s_pos = (zi * zt_pos).sum(dim=-1)
        s_neg = (zi * zt_neg).sum(dim=-1)
        return s_pos, s_neg

    if scorer == "temp":
        cpos = (zi * zt_pos).sum(dim=-1)
        cneg = (zi * zt_neg).sum(dim=-1)
        return head(cpos), head(cneg)

    if scorer in ["bilinear", "proj", "qarg"]:
        return head(zi, zt_pos), head(zi, zt_neg)

    if scorer == "energy":
        epos = head(zi, zt_pos)
        eneg = head(zi, zt_neg)
        return (-epos), (-eneg)

    raise ValueError(f"Unknown scorer: {scorer}")


def write_csv_rows(path: str, rows: List[dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)
    cols = ["seed", "scorer", "category", "acc", "n"]
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(r)


# -----------------------
# Main
# -----------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", type=str, required=True, choices=["clip", "temp", "bilinear", "proj", "energy", "qarg"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", type=str, default=None, help="required for scorer != clip")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--coco_image_root", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--split", type=str, default="test")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    dataset = SugarCrepePairs(args.data_root, args.coco_image_root, split=args.split)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    clip_model, preprocess, tokenizer = build_clip(device)

    with torch.no_grad():
        dummy = torch.randn(1, 3, 224, 224, device=device)
        embed_dim = clip_model.encode_image(dummy).shape[-1]
    print(f"[Embed dim] {embed_dim}")

    head = None
    if args.scorer != "clip":
        if args.ckpt is None:
            raise ValueError("--ckpt is required for scorer != clip")
        head, _ = load_head_from_ckpt(args, device, embed_dim)

    correct: Dict[str, int] = {}
    total: Dict[str, int] = {}

    for img_paths, pos_caps, neg_caps, cats in tqdm(loader, desc="SugarCrepe"):
        zi = encode_images(clip_model, preprocess, img_paths, device)
        zt_pos = encode_texts(clip_model, tokenizer, pos_caps, device)
        zt_neg = encode_texts(clip_model, tokenizer, neg_caps, device)

        s_pos, s_neg = score_pairs(args, head, zi, zt_pos, zt_neg)
        pred = (s_pos > s_neg).long().cpu().tolist()

        for p, c in zip(pred, cats):
            correct[c] = correct.get(c, 0) + int(p == 1)
            total[c] = total.get(c, 0) + 1

    rows = []
    for c in sorted(total.keys()):
        acc = correct.get(c, 0) / max(1, total[c])
        rows.append({"seed": args.seed, "scorer": args.scorer, "category": c, "acc": f"{acc:.6f}", "n": total[c]})

    write_csv_rows(args.out_csv, rows)
    print(f"[OK] wrote: {args.out_csv}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()