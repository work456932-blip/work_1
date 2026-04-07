# R-MEM Retrieval — Run Guide (Flickr30k / COCO / SugarCrepe)

## 1) Create env
conda create -n rmem python=3.10 -y
conda activate rmem

## 2) Install PyTorch (choose your CUDA)
# CUDA 12.1
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio

# OR CUDA 11.8
# pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio

## 3) Install deps
pip install -r requirements.txt

---

# Dataset Options

This project uses:

- **one training script**: `train.py`
- **three evaluation scripts**:
  - `eval_flickr.py`
  - `eval_coco.py`
  - `eval_sugarcrepe.py`

Recommended usage:

- train a checkpoint with `train.py`
- evaluate Flickr30k with `eval_flickr.py`
- evaluate COCO with `eval_coco.py`
- evaluate SugarCrepe with `eval_sugarcrepe.py`

---

# 4) Train on Flickr30k

python src/train.py --model ViT-L-14 --pretrained openai ^
  --batch_size 64 --epochs 2 --lr 2e-4 --fp16 ^
  --tau 0.07 --lam_curv 0.1 --sigma 0.03 ^
  --out runs/rmem_flickr

# 5) Evaluate on Flickr30k

python src/eval_flickr.py --ckpt runs/rmem_flickr/ckpt_ep2.pt --batch_size 64

---

# 6) Train on COCO

python src/train.py --model ViT-L-14 --pretrained openai ^
  --batch_size 64 --epochs 2 --lr 2e-4 --fp16 ^
  --tau 0.07 --lam_curv 0.1 --sigma 0.03 ^
  --out runs/rmem_coco

# 7) Evaluate on COCO

python src/eval_coco.py --ckpt runs/rmem_coco/ckpt_ep2.pt --batch_size 64

---

# 8) Evaluate on SugarCrepe

python src/eval_sugarcrepe.py --ckpt runs/rmem_flickr/ckpt_ep2.pt --batch_size 64

# OR evaluate a COCO-trained checkpoint
python src/eval_sugarcrepe.py --ckpt runs/rmem_coco/ckpt_ep2.pt --batch_size 64

---

# Notes

- **Flickr30k**: standard image-text retrieval benchmark.
- **COCO**: standard large-scale image-text retrieval benchmark.
- **SugarCrepe**: compositional evaluation benchmark, usually used for evaluation rather than main training.
- `train.py` is shared across datasets.
- Use the corresponding evaluation script for each dataset.
- Output checkpoints are saved under `runs/`.