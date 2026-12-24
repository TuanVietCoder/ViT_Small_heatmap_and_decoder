# [DECODER A] Huấn luyện / dự đoán decoder A (gắn sau phần nền E3+). Cờ ablation: --no-dn, --no-mm, --stages, --l1.
"""Huấn luyện / suy luận Đề xuất A, cùng cấu hình với baseline mạnh E3+ (aug device + hình học, 100 epoch, 768 px,
batch 8, AdamW 5e-4 / backbone x0.1, warmup 2 + cosine, AMP, clip 1.0, σ=3, MSE trọng số).
Chỉ khác: decoder có thêm nhánh tinh chỉnh lặp + loss Laplace theo mm (+ khử nhiễu). Chọn checkpoint theo val 'ref'.

  python src/train_refine_a.py --selftest
  python src/train_refine_a.py --epochs 100 --seed 2 --name refA_s3 --resume
  python src/train_refine_a.py --predict --name refA_s3 --split test
Ablation: --no-dn (bỏ khử nhiễu), --no-mm [--nomm-cell-mm 1.05] (bán kính theo ô cố định), --stages 1, --l1.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch

import train_vit_heatmap as T
from common import RESULTS_DIR, RUNS_DIR, make_frame, pick_device, pred_path
from refine_a import ARCH_A, VitRefineA, laplace_nll_mm, make_noise, selftest
from train_vit_ms2 import GeoMSDataset, MSDataset, metrics


def run_eval(model, loader, device, use_amp, imgsz):
    model.eval()
    ids, outs, confs = [], {"cent": [], "ref": []}, []
    with torch.no_grad():
        for b in loader:
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                heat, p0, conf, st, _ = model(b["image"].to(device), b["cell_mm"].to(device))
            for k, v in (("cent", p0), ("ref", st[-1][0])):
                i, xo, c = T.decode_to_orig(v.float(), conf, b, model.hm, imgsz)
                outs[k].append(xo)
            ids += list(i); confs.append(c)
    return ids, {k: np.concatenate(v) for k, v in outs.items()}, np.concatenate(confs)


def build(a, pretrained=True):
    return VitRefineA(a.model, a.imgsz, pretrained=pretrained, stages=a.stages, use_mm=not a.no_mm,
                      fixed_cell_mm=a.nomm_cell_mm)


def train(a):
    from evaluate import mre
    if a.seed is not None:
        T.set_seed(a.seed)
    device = pick_device(a.device); device = "cuda" if device == "0" else device
    use_amp = str(device).startswith("cuda")
    out_dir = RUNS_DIR / a.name / "weights"; out_dir.mkdir(parents=True, exist_ok=True)
    tr = GeoMSDataset("train", a.imgsz, a.sigma, augment=True, aug_mode="device", rot=a.rot, scale=a.gscale, shift=a.shift)
    va = MSDataset("valid", a.imgsz, a.sigma, augment=False)
    gen = None
    if a.seed is not None:
        gen = torch.Generator(); gen.manual_seed(a.seed)
    tl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=use_amp,
                                     drop_last=True, persistent_workers=a.workers > 0, generator=gen,
                                     worker_init_fn=T._worker_init(a.seed) if a.seed is not None else None)
    vl = torch.utils.data.DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    model = build(a).to(device)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr * a.backbone_lr_mult},
                             {"params": model.decoder.parameters(), "lr": a.lr}], weight_decay=0.05)
    warm = max(a.warmup, 1)
    lam = lambda e: (e + 1) / warm if e < warm else max(0.01, 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, a.epochs - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    meta = {"arch": ARCH_A, "model_name": a.model, "imgsz": a.imgsz, "sigma": a.sigma, "hm": model.hm,
            "cfg": model.cfg, "no_dn": a.no_dn, "l1": a.l1}
    best, hist, start = 1e9, [], 0
    last = out_dir / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["meta"].get("arch") == ARCH_A and "opt" in ck:
            model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"]); start, best, hist = ck["epoch"] + 1, ck["best_mre"], ck["history"]
            print(f"Resume từ epoch {start} (best val {best:.3f})")
    lw = (0.5, 0.75, 1.0)[-a.stages:]
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); L, R, E = [], [], []
        ramp = min(1.0, (ep + 1) / a.ref_warm)          # tăng dần trọng số nhánh tinh chỉnh
        for b in tl:
            x, y = b["image"].to(device, non_blocking=True), b["heatmap"].to(device, non_blocking=True)
            gt, cm = b["kpt"].to(device), b["cell_mm"].to(device)
            noise = None if a.no_dn else make_noise(gt, cm)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                heat, p0, conf, outs, dn = model(x, cm, noise=noise)
            lh = ((1.0 + a.fg_weight * y) * (heat.float() - y) ** 2).mean()
            lr_ = 0.0; e_last = None
            for w, (p, lb) in zip(lw, outs):
                nll, e = laplace_nll_mm(p.float(), lb.float(), gt, cm)
                lr_ = lr_ + w * (e if a.l1 else nll); e_last = e
            if dn is not None:
                for w, (p, lb) in zip(lw, dn):
                    nll, e = laplace_nll_mm(p.float(), lb.float(), gt, cm)
                    lr_ = lr_ + a.lam_dn * w * (e if a.l1 else nll)
            loss = lh + a.lam_ref * ramp * lr_
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            L.append(lh.item()); R.append(float(lr_.detach())); E.append(float(e_last.detach()))
        sched.step()
        ids, outs_, conf = run_eval(model, vl, device, use_amp, a.imgsz)
        v = {k: mre(make_frame(ids, o, conf), "valid") for k, o in outs_.items()}
        hist.append({"epoch": ep, "loss_heat": float(np.mean(L)), "loss_ref": float(np.mean(R)),
                     "train_err_mm": float(np.mean(E)), **{f"val_{k}": x for k, x in v.items()}})
        print(f"epoch {ep:03d}/{a.epochs} heat {np.mean(L):.5f} ref {np.mean(R):.3f} err_mm {np.mean(E):.3f} "
              f"val cent {v['cent']:.3f} ref {v['ref']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if v["ref"] < best:
            best = v["ref"]; T.save_checkpoint(out_dir / "best_mre.pt", model, meta)
        T.save_checkpoint(last, model, meta, {"opt": opt.state_dict(), "sched": sched.state_dict(),
                                              "scaler": scaler.state_dict(), "epoch": ep, "best_mre": best, "history": hist})
        pd.DataFrame(hist).to_csv(RESULTS_DIR / f"checkpoint_selection_{a.name}.csv", index=False)
    print(f"Best val (ref) {best:.3f} mm")


def predict(a):
    device = pick_device(a.device); device = "cuda" if device == "0" else device
    use_amp = str(device).startswith("cuda")
    ck = torch.load(RUNS_DIR / a.name / "weights" / "best_mre.pt", map_location="cpu", weights_only=False)
    m, c = ck["meta"], ck["meta"]["cfg"]
    model = VitRefineA(m["model_name"], m["imgsz"], pretrained=False, stages=c["stages"], use_mm=c["use_mm"],
                       fixed_cell_mm=c.get("fixed_cell_mm", 0.45))  # checkpoint cũ không lưu giá trị này: 0,45
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()
    ds = MSDataset(a.split, m["imgsz"], m["sigma"], augment=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    ids, outs, conf = run_eval(model, dl, device, use_amp, m["imgsz"])
    for k, o in outs.items():
        df = make_frame(ids, o, conf)
        p = pred_path(f"{a.name}_{k}", a.split); p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        print(a.split, k, {n: round(float(v), 3) for n, v in metrics(df, a.split).items()}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--predict", action="store_true")
    ap.add_argument("--split", default="test"); ap.add_argument("--model", default="vit_small_patch16_224")
    ap.add_argument("--imgsz", type=int, default=768); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1); ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=3.0); ap.add_argument("--fg-weight", type=float, default=10.0)
    ap.add_argument("--rot", type=float, default=10.0); ap.add_argument("--gscale", type=float, default=0.1)
    ap.add_argument("--shift", type=float, default=0.05)
    ap.add_argument("--lam-ref", type=float, default=0.01, help="trọng số loss tinh chỉnh (mm)")
    ap.add_argument("--lam-dn", type=float, default=0.5, help="trọng số nhóm khử nhiễu")
    ap.add_argument("--ref-warm", type=int, default=5, help="số epoch tăng dần trọng số tinh chỉnh")
    ap.add_argument("--stages", type=int, default=3)
    ap.add_argument("--no-dn", action="store_true"); ap.add_argument("--no-mm", action="store_true")
    ap.add_argument("--nomm-cell-mm", type=float, default=1.05,
                    help="--no-mm: kích thước ô chung (mm/ô); 1,05 là bản đúng, 0,45 là bản đặt nhầm cũ")
    ap.add_argument("--l1", action="store_true")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default="refA"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    predict(a) if a.predict else train(a)


if __name__ == "__main__":
    main()
