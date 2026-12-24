# [E3+] Huấn luyện / dự đoán E3+ = E3 + tăng cường hình học (xoay, co giãn, dịch), 100 epoch.
# Chạy với cờ --e3 --geo --lam-off 0. Không có --e3 thì là E8 (thử nghiệm phụ, không dùng).
"""E8: huấn luyện / suy luận decoder đa mức + offset + loss theo mm (xem vit_ms.py).

    python src/train_vit_ms.py --selftest
    python src/train_vit_ms.py --aug device --epochs 60 --imgsz 768 --batch 8 --seed 1 --name vit_ms_s1 --resume
    python src/train_vit_ms.py --predict --name vit_ms_s1 --split test

Giữ nguyên điều kiện của E3 (aug device, sigma 3, MSE trọng số, AdamW 5e-4 / backbone x0.1, warmup 2,
cosine, AMP, clip 1.0, 60 epoch); chỉ khác decoder và thêm loss offset theo mm.
Giải mã: cent = trọng tâm 7x7 (như E3); off = ô đỉnh + offset; avg = trung bình hai cách.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import pandas as pd
import torch

import train_vit_heatmap as T
from common import NUM_KPTS, RESULTS_DIR, RUNS_DIR, load_gt, load_meta, make_frame, pick_device, pred_path, to_xy
from vit_ms import ARCH_MS, VitMS, selftest


class MSDataset(T.CephHeatmapDS):
    """Thêm: toạ độ GT theo ô lưới stride 4 và kích thước ô theo mm (x, y) của từng ảnh."""

    def __getitem__(self, i):
        s = super().__getitem__(i)
        m = self.meta.iloc[i]
        k = self.gt.loc[m["id"], T.xy_columns()].to_numpy(dtype=np.float64).reshape(NUM_KPTS, 2)
        k = k * np.array([self.hm / m["orig_w"], self.hm / m["orig_h"]])  # orig px -> ô lưới
        ps = float(m["pixel_size"])
        s["kpt"] = torch.from_numpy(k.astype(np.float32))
        s["cell_mm"] = torch.tensor([ps * m["orig_w"] / self.hm, ps * m["orig_h"] / self.hm], dtype=torch.float32)
        return s


class GeoMSDataset(MSDataset):
    """MSDataset + tăng cường hình học (xoay, co giãn, dịch). Biến đổi cả điểm mốc, heatmap và kích thước ô (mm).

    Co giãn s phóng to ảnh s lần nên mỗi ô lưới ứng với mm/s: cell_mm được chia s để loss mm vẫn đúng.
    """

    def __init__(self, *args, rot=10.0, scale=0.1, shift=0.05, **kw):
        super().__init__(*args, **kw)
        self.rot, self.scale, self.shift = rot, scale, shift

    def __getitem__(self, i):
        import cv2
        from common import ROOT
        m = self.meta.iloc[i]
        img = cv2.imread(str(ROOT / m["image"]), cv2.IMREAD_GRAYSCALE)
        k = self.gt.loc[m["id"], T.xy_columns()].to_numpy(dtype=np.float64).reshape(NUM_KPTS, 2)
        k = k * np.array([self.imgsz / m["orig_w"], self.imgsz / m["orig_h"]])  # orig px -> px ảnh imgsz
        img = T.photometric(img, self.aug_mode)
        img = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA)
        ang = np.random.uniform(-self.rot, self.rot)
        s = np.random.uniform(1 - self.scale, 1 + self.scale)
        tx, ty = np.random.uniform(-self.shift, self.shift, 2) * self.imgsz
        c = self.imgsz / 2
        M = cv2.getRotationMatrix2D((c, c), ang, s)
        M[:, 2] += (tx, ty)
        img = cv2.warpAffine(img, M, (self.imgsz, self.imgsz), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=int(img.mean()))
        k = k @ M[:, :2].T + M[:, 2]
        sc = self.hm / self.imgsz
        kh = k * sc  # toạ độ theo ô lưới
        inside = (kh >= 0).all(-1) & (kh <= self.hm - 1).all(-1)
        hm = np.zeros((NUM_KPTS, self.hm, self.hm), dtype=np.float32)
        for j in range(NUM_KPTS):
            if inside[j]:
                hm[j] = T.gaussian_heatmap(self.hm, self.hm, kh[j, 0], kh[j, 1], self.sigma)
        kh[~inside] = np.nan
        x = torch.from_numpy(img.astype(np.float32) / 255.0)[None].repeat(3, 1, 1)
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        ps = float(m["pixel_size"])
        return {"image": x, "heatmap": torch.from_numpy(hm), "id": m["id"], "orig_w": float(m["orig_w"]),
                "orig_h": float(m["orig_h"]), "pixel_size": ps, "kpt": torch.from_numpy(kh.astype(np.float32)),
                "cell_mm": torch.tensor([ps * m["orig_w"] / self.hm, ps * m["orig_h"] / self.hm], dtype=torch.float32) / s}


class E3Wrap(torch.nn.Module):
    """Decoder E3 (ViT + 2 ConvTranspose) cùng giao diện (heat, off) để so công bằng; offset = 0, không dùng."""

    def __init__(self, name, imgsz, pretrained=True):
        super().__init__()
        e = T.VitHeatmap(name, imgsz, pretrained=pretrained)
        self.backbone = e.backbone
        self.decoder = torch.nn.ModuleList([e.decoder, e.final])
        self.hm, self.cfg = e.hm, {}
        self._e = e

    def forward(self, x):
        h = self._e(x)
        return h, torch.zeros(h.shape[0], 2 * h.shape[1], h.shape[2], h.shape[3], device=h.device, dtype=h.dtype)


def offset_loss_mm(off, kpt, cell_mm):
    """off (B,2K,H,W); kpt (B,K,2) theo ô; cell_mm (B,2). Sai số Euclid (mm) tại ô chứa điểm mốc."""
    b, _, h, w = off.shape
    k = kpt.shape[1]
    ok = torch.isfinite(kpt).all(-1)
    kpt = torch.where(ok[..., None], kpt, torch.zeros_like(kpt))  # điểm ra ngoài ảnh: tránh NaN/chỉ số rác
    c = kpt.round().clamp(0, w - 1)
    cx, cy = c[..., 0].long(), c[..., 1].long()
    o = off.view(b, k, 2, h, w)
    bi = torch.arange(b, device=off.device)[:, None].expand(b, k)
    ki = torch.arange(k, device=off.device)[None].expand(b, k)
    pred = o[bi, ki, :, cy, cx]  # (B,K,2)
    err = (pred - (kpt - c)) * cell_mm[:, None, :]
    d = torch.sqrt((err ** 2).sum(-1) + 1e-6)
    return (d * ok).sum() / ok.sum().clamp(min=1)


def decode(heat, off):
    """Trả về dict {cent, off, avg}: toạ độ theo ô lưới (B,K,2) và conf (B,K)."""
    xy_c, conf = T.soft_argmax_2d(heat)
    b, k, h, w = heat.shape
    idx = heat.float().reshape(b, k, -1).argmax(-1)
    cy, cx = idx // w, idx % w
    o = off.float().view(b, k, 2, h, w)
    bi = torch.arange(b, device=heat.device)[:, None].expand(b, k)
    ki = torch.arange(k, device=heat.device)[None].expand(b, k)
    d = o[bi, ki, :, cy, cx]
    xy_o = torch.stack([cx, cy], -1).float() + d
    return {"cent": xy_c, "off": xy_o, "avg": (xy_c + xy_o) / 2}, conf


def run_eval(model, loader, device, use_amp, imgsz):
    model.eval()
    ids, outs, confs = [], {"cent": [], "off": [], "avg": []}, []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                heat, off = model(batch["image"].to(device))
            xy, conf = decode(heat, off)
            for kmode, v in xy.items():
                i, xo, c = T.decode_to_orig(v, conf, batch, model.hm, imgsz)
                outs[kmode].append(xo)
            ids += list(i)
            confs.append(c)
    return ids, {k: np.concatenate(v) for k, v in outs.items()}, np.concatenate(confs)


def metrics(df, split):
    gt = load_gt(split).set_index("id").loc[list(df["id"])]
    ps = load_meta().set_index("id").loc[list(df["id"]), "pixel_size"].to_numpy()
    e = np.linalg.norm(to_xy(df) - to_xy(gt.reset_index()), axis=-1) * ps[:, None]
    return {"MRE": e.mean(), "SD": e.std(), **{f"SDR@{t}": 100 * (e <= t).mean() for t in (2, 2.5, 3, 4)},
            "outl>5": int((e > 5).sum())}


def train(a):
    from evaluate import mre

    if a.seed is not None:
        T.set_seed(a.seed)
    device = pick_device(a.device)
    device = "cuda" if device == "0" else device
    use_amp = str(device).startswith("cuda")
    out_dir = RUNS_DIR / a.name / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = (GeoMSDataset("train", a.imgsz, a.sigma, augment=True, aug_mode=a.aug, rot=a.rot, scale=a.gscale, shift=a.shift)
          if a.geo else MSDataset("train", a.imgsz, a.sigma, augment=True, aug_mode=a.aug))
    va = MSDataset("valid", a.imgsz, a.sigma, augment=False)
    gen = None
    if a.seed is not None:
        gen = torch.Generator()
        gen.manual_seed(a.seed)
    tl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=use_amp,
                                     drop_last=True, persistent_workers=a.workers > 0, generator=gen,
                                     worker_init_fn=T._worker_init(a.seed) if a.seed is not None else None)
    vl = torch.utils.data.DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    model = (E3Wrap(a.model, a.imgsz) if a.e3 else VitMS(a.model, a.imgsz)).to(device)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr * a.backbone_lr_mult},
                             {"params": model.decoder.parameters(), "lr": a.lr}], weight_decay=0.05)
    warm = max(a.warmup, 1)
    lam = lambda e: (e + 1) / warm if e < warm else max(0.01, 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, a.epochs - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    meta = {"arch": ARCH_MS, "model_name": a.model, "imgsz": a.imgsz, "sigma": a.sigma, "hm": model.hm, "aug": a.aug,
            "cfg": model.cfg, "e3": a.e3, "geo": a.geo}
    best, hist, start = 1e9, [], 0
    last = out_dir / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["meta"].get("arch") == ARCH_MS and "opt" in ck:
            model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"]); start, best, hist = ck["epoch"] + 1, ck["best_mre"], ck["history"]
            print(f"Resume từ epoch {start} (best val {best:.3f})")
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); L = []; Lo = []
        for b in tl:
            x, y = b["image"].to(device, non_blocking=True), b["heatmap"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                heat, off = model(x)
            heat, off = heat.float(), off.float()
            lh = ((1.0 + a.fg_weight * y) * (heat - y) ** 2).mean()
            lo = offset_loss_mm(off, b["kpt"].to(device), b["cell_mm"].to(device))
            loss = lh + a.lam_off * lo
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            L.append(lh.item()); Lo.append(lo.item())
        sched.step()
        ids, outs, conf = run_eval(model, vl, device, use_amp, a.imgsz)
        v = {k: mre(make_frame(ids, o, conf), "valid") for k, o in outs.items()}
        sel = v[a.select]
        hist.append({"epoch": ep, "loss_heat": float(np.mean(L)), "loss_off_mm": float(np.mean(Lo)),
                     **{f"val_{k}": x for k, x in v.items()}})
        print(f"epoch {ep:03d}/{a.epochs} heat {np.mean(L):.5f} off_mm {np.mean(Lo):.3f} "
              f"val cent {v['cent']:.3f} off {v['off']:.3f} avg {v['avg']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if sel < best:
            best = sel; T.save_checkpoint(out_dir / "best_mre.pt", model, meta)
        T.save_checkpoint(last, model, meta, {"opt": opt.state_dict(), "sched": sched.state_dict(),
                                              "scaler": scaler.state_dict(), "epoch": ep, "best_mre": best, "history": hist})
        pd.DataFrame(hist).to_csv(RESULTS_DIR / f"checkpoint_selection_{a.name}.csv", index=False)
    print(f"Best val ({a.select}) {best:.3f} mm")


def predict(a):
    device = pick_device(a.device)
    device = "cuda" if device == "0" else device
    use_amp = str(device).startswith("cuda")
    ck = torch.load(RUNS_DIR / a.name / "weights" / "best_mre.pt", map_location="cpu", weights_only=False)
    m = ck["meta"]
    if m.get("e3"):
        model = E3Wrap(m["model_name"], m["imgsz"], pretrained=False)
    else:
        model = VitMS(m["model_name"], m["imgsz"], pretrained=False, **{k: v for k, v in m["cfg"].items() if k != "levels"},
                      levels=tuple(m["cfg"]["levels"]))
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()
    ds = MSDataset(a.split, m["imgsz"], m["sigma"], augment=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    ids, outs, conf = run_eval(model, dl, device, use_amp, m["imgsz"])
    for k, o in outs.items():
        df = make_frame(ids, o, conf)
        p = pred_path(f"{a.name}_{k}", a.split)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        print(a.split, k, {n: round(float(v), 3) for n, v in metrics(df, a.split).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="vit_small_patch16_224")
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=3.0)
    ap.add_argument("--fg-weight", type=float, default=10.0)
    ap.add_argument("--lam-off", type=float, default=0.02, help="trọng số loss offset (mm)")
    ap.add_argument("--select", choices=["cent", "off", "avg"], default="cent", help="cách giải mã chọn checkpoint (valid)")
    ap.add_argument("--aug", choices=["basic", "device"], default="device")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default="vit_ms")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--geo", action="store_true", help="tăng cường hình học (xoay/co giãn/dịch)")
    ap.add_argument("--rot", type=float, default=10.0)
    ap.add_argument("--gscale", type=float, default=0.1)
    ap.add_argument("--shift", type=float, default=0.05)
    ap.add_argument("--e3", action="store_true", help="dùng decoder E3 (so sánh công bằng); nên kèm --lam-off 0")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    predict(a) if a.predict else train(a)


if __name__ == "__main__":
    main()
