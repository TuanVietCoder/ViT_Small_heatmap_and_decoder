# [E3] Mô hình E3: encoder ViT-Small + decoder heatmap (2 ConvTranspose, stride 4) + trọng tâm 7x7. Huấn luyện E3.
# E3+ và decoder A dùng lại dataset, loss heatmap và cách giải mã trong file này.
"""Huấn luyện ViT-Small + decoder deconv (stride 4) + 29 heatmap Gaussian (timm, Apache-2.0).

Khác bản cũ (heatmap stride 16, mean-pool token + MLP):
  * giữ nguyên lưới token 2D, giải mã bằng 2 tầng ConvTranspose -> heatmap stride 4 (192x192 ở 768 px);
  * giải mã điểm bằng trọng tâm cục bộ quanh đỉnh (sub-pixel), không dùng softmax toàn ảnh;
  * loss MSE có trọng số vùng gần đỉnh; lr backbone nhỏ hơn head; warmup + cosine; AMP; gradient clip;
  * --resume: train tiếp từ last.pt (Colab hay bị ngắt);
  * --aug device: tăng cường theo kiểu thiết bị (gamma, tương phản, CLAHE, nhiễu, mờ).

    python src/train_vit_heatmap.py --epochs 60 --imgsz 768 --batch 8 --name vit_dec --resume
    -> runs/pose/vit_dec/weights/best_mre.pt  (state_dict + meta)
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import (
    NUM_KPTS,
    RESULTS_DIR,
    ROOT,
    RUNS_DIR,
    load_gt,
    load_meta,
    make_frame,
    pick_device,
    xy_columns,
)

try:
    import timm
except ImportError as e:
    raise SystemExit("Cần timm: pip install timm") from e

ARCH = "vit_deconv_s4"  # ghi vào checkpoint; bản cũ (stride 16) không có khoá này


def gaussian_heatmap(h: int, w: int, x: float, y: float, sigma: float) -> np.ndarray:
    gx = np.exp(-((np.arange(w, dtype=np.float32) - x) ** 2) / (2 * sigma ** 2))
    gy = np.exp(-((np.arange(h, dtype=np.float32) - y) ** 2) / (2 * sigma ** 2))
    return np.outer(gy, gx).astype(np.float32)


def photometric(img: np.ndarray, mode: str) -> np.ndarray:
    """Tăng cường độ sáng. 'basic' = bản cũ; 'device' = mô phỏng khác biệt giữa các máy chụp."""
    out = img.astype(np.float32)
    if np.random.rand() < 0.5:
        out *= np.random.uniform(0.85, 1.15)
    if mode == "device":
        if np.random.rand() < 0.5:  # gamma
            out = 255.0 * np.clip(out / 255.0, 0, 1) ** np.random.uniform(0.7, 1.4)
        if np.random.rand() < 0.5:  # tương phản quanh trung bình
            m = float(out.mean())
            out = (out - m) * np.random.uniform(0.7, 1.3) + m
        out = np.clip(out, 0, 255).astype(np.uint8)
        if np.random.rand() < 0.3:  # CLAHE
            clahe = cv2.createCLAHE(clipLimit=float(np.random.uniform(1.0, 4.0)), tileGridSize=(8, 8))
            out = clahe.apply(out)
        out = out.astype(np.float32)
        if np.random.rand() < 0.3:  # nhiễu
            out += np.random.randn(*out.shape).astype(np.float32) * np.random.uniform(2, 8)
        if np.random.rand() < 0.2:  # mờ nhẹ
            k = int(np.random.choice([3, 5]))
            out = cv2.GaussianBlur(out, (k, k), 0)
    return np.clip(out, 0, 255).astype(np.uint8)


class CephHeatmapDS(Dataset):
    def __init__(self, split: str, imgsz: int, sigma: float, augment: bool, aug_mode: str = "basic"):
        self.meta = load_meta()
        self.meta = self.meta[self.meta["split"] == split].reset_index(drop=True)
        self.gt = load_gt(split).set_index("id")
        self.imgsz = imgsz
        self.sigma = sigma
        self.augment = augment
        self.aug_mode = aug_mode
        self.hm = imgsz // 4  # stride 4

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        m = self.meta.iloc[i]
        img = cv2.imread(str(ROOT / m["image"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(m["image"])
        kpts = self.gt.loc[m["id"], xy_columns()].to_numpy(dtype=np.float64).reshape(NUM_KPTS, 2)
        # scale GT (orig px) -> stored image px
        kpts = kpts * np.array([m["w"] / m["orig_w"], m["h"] / m["orig_h"]])

        if self.augment:
            img = photometric(img, self.aug_mode)

        img_r = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA)
        sx, sy = self.imgsz / m["w"], self.imgsz / m["h"]
        kpts_r = kpts * np.array([sx, sy])

        hm = np.zeros((NUM_KPTS, self.hm, self.hm), dtype=np.float32)
        scale_hm = self.hm / self.imgsz
        for j, (x, y) in enumerate(kpts_r):
            if not np.isfinite(x):
                continue
            hm[j] = gaussian_heatmap(self.hm, self.hm, x * scale_hm, y * scale_hm, self.sigma)

        x = torch.from_numpy(img_r.astype(np.float32) / 255.0)[None].repeat(3, 1, 1)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        x = (x - mean) / std
        return {
            "image": x,
            "heatmap": torch.from_numpy(hm),
            "id": m["id"],
            "orig_w": float(m["orig_w"]),
            "orig_h": float(m["orig_h"]),
            "pixel_size": float(m["pixel_size"]),
        }


class VitHeatmap(nn.Module):
    """ViT (timm) -> lưới token 2D -> 2x ConvTranspose (x4) -> 1x1 conv ra n_kpts heatmap."""

    def __init__(self, model_name: str = "vit_small_patch16_224", imgsz: int = 768, n_kpts: int = NUM_KPTS,
                 dec_ch: int = 256, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, img_size=imgsz)
        dim = self.backbone.num_features
        self.grid = imgsz // 16
        self.hm = imgsz // 4
        self.n_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, dec_ch, 4, 2, 1, bias=False),
            nn.GroupNorm(32, dec_ch),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(dec_ch, dec_ch, 4, 2, 1, bias=False),
            nn.GroupNorm(32, dec_ch),
            nn.ReLU(inplace=True),
        )
        self.final = nn.Conv2d(dec_ch, n_kpts, 1)
        self.n_kpts = n_kpts

    def forward(self, x):
        feats = self.backbone.forward_features(x)  # (B, prefix + g*g, C)
        tok = feats[:, self.n_prefix:, :]
        b, n, c = tok.shape
        if n != self.grid * self.grid:
            raise RuntimeError(f"Số token {n} khác lưới {self.grid}x{self.grid}")
        tok = tok.transpose(1, 2).reshape(b, c, self.grid, self.grid)
        return self.final(self.decoder(tok))


def soft_argmax_2d(hm: torch.Tensor, win: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """hm (B, K, H, W) -> xy toạ độ heatmap (B, K, 2), đỉnh (B, K).

    Lấy đỉnh (argmax) rồi tính trọng tâm trong cửa sổ win x win quanh đỉnh -> sai số dưới 1 ô lưới.
    """
    hm = hm.float()
    b, k, h, w = hm.shape
    conf, idx = hm.reshape(b, k, -1).max(-1)
    cy, cx = idx // w, idx % w
    r = win // 2
    offs = torch.arange(-r, r + 1, device=hm.device)
    ys = (cy[..., None] + offs).clamp(0, h - 1)  # (B, K, win)
    xs = (cx[..., None] + offs).clamp(0, w - 1)
    bi = torch.arange(b, device=hm.device)[:, None, None, None]
    ki = torch.arange(k, device=hm.device)[None, :, None, None]
    patch = hm[bi, ki, ys[..., :, None], xs[..., None, :]].clamp(min=0)  # (B, K, win, win)
    s = patch.sum((-1, -2))
    wgt = patch / (s[..., None, None] + 1e-8)
    x = (wgt * xs[..., None, :].float()).sum((-1, -2))
    y = (wgt * ys[..., :, None].float()).sum((-1, -2))
    ok = s > 1e-6
    x = torch.where(ok, x, cx.float())
    y = torch.where(ok, y, cy.float())
    return torch.stack([x, y], -1), conf


def decode_to_orig(xy_hm, conf, batch, hm_size, imgsz):
    """xy heatmap -> pixel ảnh gốc (ảnh lưu được resize thẳng về imgsz, không letterbox)."""
    scale = imgsz / hm_size
    xy_img = xy_hm * scale
    out_xy, out_c, ids = [], [], []
    for i in range(len(batch["id"])):
        ow, oh = batch["orig_w"][i], batch["orig_h"][i]
        xy = xy_img[i].detach().cpu().numpy().copy()
        xy[:, 0] = xy[:, 0] / imgsz * float(ow)
        xy[:, 1] = xy[:, 1] / imgsz * float(oh)
        out_xy.append(xy)
        out_c.append(conf[i].detach().cpu().numpy())
        ids.append(batch["id"][i])
    return ids, np.stack(out_xy), np.stack(out_c)


def save_checkpoint(path: Path, model: nn.Module, meta: dict, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {"state_dict": model.state_dict(), "meta": meta}
    if extra:
        obj.update(extra)
    torch.save(obj, path)


def load_model(weights: Path, device: str) -> tuple[VitHeatmap, dict]:
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    if meta.get("arch") != ARCH:
        raise SystemExit(f"{weights} là checkpoint kiến trúc cũ (stride 16), không nạp được. Hãy train lại bằng bản mới.")
    model = VitHeatmap(meta["model_name"], meta["imgsz"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, meta


def set_seed(seed: int) -> None:
    """Cố định ngẫu nhiên cho khởi tạo decoder, thứ tự batch và augmentation (không ép thuật toán xác định)."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(seed: int):
    def init(worker_id: int) -> None:
        np.random.seed(seed + worker_id)

    return init


def train(args) -> Path:
    from evaluate import mre

    if args.seed is not None:
        set_seed(args.seed)
    device = pick_device(args.device)
    if device == "0":
        device = "cuda"
    use_amp = str(device).startswith("cuda")
    dev_type = "cuda" if use_amp else "cpu"
    out_dir = RUNS_DIR / args.name / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CephHeatmapDS("train", args.imgsz, args.sigma, augment=True, aug_mode=args.aug)
    val_ds = CephHeatmapDS("valid", args.imgsz, args.sigma, augment=False)
    gen = None
    if args.seed is not None:
        gen = torch.Generator()
        gen.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=use_amp, drop_last=True, persistent_workers=args.workers > 0,
                              generator=gen,
                              worker_init_fn=_worker_init(args.seed) if args.seed is not None else None)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = VitHeatmap(args.model, args.imgsz).to(device)
    head_params = list(model.decoder.parameters()) + list(model.final.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.lr * args.backbone_lr_mult},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=0.05,
    )
    warm = max(args.warmup, 1)

    def lr_lambda(e: int) -> float:
        if e < warm:
            return (e + 1) / warm
        return max(0.01, 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, args.epochs - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    meta = {"arch": ARCH, "model_name": args.model, "imgsz": args.imgsz, "sigma": args.sigma, "hm": model.hm,
            "aug": args.aug}

    best_mre, best_path = 1e9, out_dir / "best_mre.pt"
    history: list[dict] = []
    start = 0
    last_path = out_dir / "last.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck.get("meta", {}).get("arch") == ARCH and "opt" in ck:
            model.load_state_dict(ck["state_dict"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            start, best_mre, history = ck["epoch"] + 1, ck["best_mre"], ck["history"]
            print(f"Resume từ epoch {start} (best val MRE {best_mre:.3f} mm)")
        else:
            print("last.pt không dùng để resume được (khác kiến trúc), train từ đầu.")

    for epoch in range(start, args.epochs):
        model.train()
        losses = []
        t0 = time.time()
        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["heatmap"].to(device, non_blocking=True)
            with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
                pred = model(x)
            pred = pred.float()
            w = 1.0 + args.fg_weight * y  # nhấn mạnh vùng quanh điểm mốc
            loss = (w * (pred - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()

        model.eval()
        ids, xys, confs = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
                    hm = model(batch["image"].to(device))
                xy, conf = soft_argmax_2d(hm)
                i, xy_o, c = decode_to_orig(xy, conf, batch, model.hm, args.imgsz)
                ids += list(i)
                xys.append(xy_o)
                confs.append(c)
        df = make_frame(ids, np.concatenate(xys), np.concatenate(confs))
        val_mre = mre(df, "valid")
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_MRE": val_mre})
        print(f"epoch {epoch:03d}/{args.epochs}  loss {np.mean(losses):.5f}  val_MRE {val_mre:.3f} mm  ({time.time()-t0:.0f}s)",
              flush=True)
        if epoch % args.save_period == 0 or epoch == args.epochs - 1:
            save_checkpoint(out_dir / f"epoch{epoch}.pt", model, meta)
        if val_mre < best_mre:
            best_mre = val_mre
            save_checkpoint(best_path, model, meta)
        save_checkpoint(last_path, model, meta, {
            "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch, "best_mre": best_mre, "history": history,
        })
        pd.DataFrame(history).to_csv(RESULTS_DIR / f"checkpoint_selection_{args.name}.csv", index=False)

    print(f"Best val MRE {best_mre:.3f} mm -> {best_path}")
    return best_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_small_patch16_224")
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4, help="lr của decoder/head")
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1, help="lr backbone = lr * hệ số này")
    ap.add_argument("--warmup", type=int, default=2, help="số epoch warmup")
    ap.add_argument("--sigma", type=float, default=3.0, help="σ heatmap trên lưới stride 4")
    ap.add_argument("--fg-weight", type=float, default=10.0, help="trọng số thêm cho vùng gần điểm mốc")
    ap.add_argument("--aug", choices=["basic", "device"], default="basic",
                    help="basic = chỉ độ sáng (như bản cũ); device = gamma/tương phản/CLAHE/nhiễu/mờ")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default="vit_dec")
    ap.add_argument("--save-period", type=int, default=10)
    ap.add_argument("--resume", action="store_true", help="train tiếp từ last.pt nếu có")
    ap.add_argument("--seed", type=int, default=None,
                    help="cố định seed (khởi tạo, thứ tự batch, augmentation); mặc định không đặt, như bản cũ")
    args = ap.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
