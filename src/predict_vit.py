# [E3] Dự đoán toạ độ bằng mô hình E3 đã huấn luyện, ghi results/predictions_vit_<split>.csv.
"""Suy luận ViT heatmap, ghi CSV cùng schema với predict.py (pixel ảnh gốc + conf).

    python src/predict_vit.py --weights runs/pose/vit_heatmap/weights/best_mre.pt --split test --config vit
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import NUM_KPTS, ROOT, load_meta, make_frame, pick_device, pred_path
from train_vit_heatmap import decode_to_orig, load_model, soft_argmax_2d


class InferDS(Dataset):
    def __init__(self, split: str, imgsz: int):
        self.meta = load_meta()
        self.meta = self.meta[self.meta["split"] == split].reset_index(drop=True)
        self.imgsz = imgsz

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        m = self.meta.iloc[i]
        img = cv2.imread(str(ROOT / m["image"]), cv2.IMREAD_GRAYSCALE)
        img_r = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img_r.astype(np.float32) / 255.0)[None].repeat(3, 1, 1)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        x = (x - mean) / std
        return {
            "image": x,
            "id": m["id"],
            "orig_w": float(m["orig_w"]),
            "orig_h": float(m["orig_h"]),
            "pixel_size": float(m["pixel_size"]),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    ap.add_argument("--config", default="vit")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = pick_device(args.device)
    if device == "0":
        device = "cuda"
    model, meta = load_model(args.weights, device)
    imgsz = int(meta["imgsz"])
    ds = InferDS(args.split, imgsz)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    ids, xys, confs = [], [], []
    with torch.no_grad():
        for batch in loader:
            hm = model(batch["image"].to(device))
            xy, conf = soft_argmax_2d(hm)
            i, xy_o, c = decode_to_orig(xy, conf, batch, model.hm, imgsz)
            ids += list(i)
            xys.append(xy_o)
            confs.append(c)
    df = make_frame(ids, np.concatenate(xys), np.concatenate(confs))
    out = pred_path(args.config, args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} ảnh -> {out}")


if __name__ == "__main__":
    main()
