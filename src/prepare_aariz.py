# [DỮ LIỆU - BƯỚC 0] Thu nhỏ ảnh, tạo data/meta.csv (pixel size, máy chụp, chia tập) và data/landmarks.csv (nhãn 29 điểm).
"""Bước 1 · Chuyển Aariz sang định dạng YOLO Pose.

Đầu ra:
    data/yolo/{train,valid,test}/{images,labels}/   ảnh JPEG đã thu nhỏ + nhãn YOLO Pose
    data/meta.csv                                   pixel size, máy chụp, kích thước gốc và kích thước đã lưu
    data/landmarks.csv                              ground-truth 29 điểm theo pixel ảnh gốc
    configs/aariz-pose.yaml                         khai báo dataset cho Ultralytics
    data/check/*.jpg                                ảnh chồng điểm để kiểm tra bằng mắt (--check)

Nếu meta/landmarks/yolo đã khớp số ảnh raw (ví dụ đã lưu trên Drive), mặc định bỏ qua.
Thêm --force để convert lại.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import (
    CONFIG_YAML,
    DATA_DIR,
    GT_CSV,
    META_CSV,
    NUM_KPTS,
    RAW_DIR,
    SOFT_TISSUE,
    SPLITS,
    SYMBOLS,
    YOLO_DIR,
    make_frame,
)

ANNOTATORS = ("Senior Orthodontists", "Junior Orthodontists")


def read_landmarks(split_dir: Path, stem: str) -> np.ndarray:
    """Trung bình nhãn của bác sĩ Senior và Junior (như dataset.py chính thức), map theo symbol."""
    points = []
    for who in ANNOTATORS:
        path = split_dir / "Annotations" / "Cephalometric Landmarks" / who / f"{stem}.json"
        if not path.exists():
            continue
        arr = np.full((NUM_KPTS, 2), np.nan)
        for lm in json.loads(path.read_text())["landmarks"]:
            if lm["symbol"] in SYMBOLS:
                arr[SYMBOLS.index(lm["symbol"])] = (lm["value"]["x"], lm["value"]["y"])
        points.append(arr)
    if not points:
        raise FileNotFoundError(f"Không có nhãn cho {stem}")
    return np.nanmean(np.stack(points), axis=0)


def yolo_label(kpts: np.ndarray, w: int, h: int, pad: float) -> str:
    valid = ~np.isnan(kpts).any(1)
    x0, y0 = kpts[valid].min(0)
    x1, y1 = kpts[valid].max(0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0, x1 = max(0.0, x0 - px), min(float(w), x1 + px)
    y0, y1 = max(0.0, y0 - py), min(float(h), y1 + py)
    parts = [0, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
    for (x, y), ok in zip(kpts, valid):
        parts += [x / w, y / h, 2] if ok else [0.0, 0.0, 0]
    return " ".join(f"{p:.6f}" if isinstance(p, float) else str(p) for p in parts)


def process(item, max_side: int, pad: float) -> dict:
    split, img_path, info = item
    stem = img_path.stem
    kpts = read_landmarks(RAW_DIR / split, stem)
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Không đọc được ảnh {img_path}")
    h0, w0 = img.shape
    scale = min(1.0, max_side / max(h0, w0))
    if scale < 1.0:
        img = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape

    out_img = YOLO_DIR / split / "images" / f"{stem}.jpg"
    cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (YOLO_DIR / split / "labels" / f"{stem}.txt").write_text(yolo_label(kpts, w0, h0, pad) + "\n")
    return {
        "meta": {
            "id": stem,
            "split": split,
            "machine": info["machine"],
            "pixel_size": float(info["pixel_size"]),
            "orig_w": w0,
            "orig_h": h0,
            "w": w,
            "h": h,
            "image": str(out_img.relative_to(DATA_DIR.parent)),
        },
        "kpts": kpts,
    }


def write_yaml() -> None:
    CONFIG_YAML.parent.mkdir(parents=True, exist_ok=True)
    kpt_names = "\n".join(f'    - "{s}"' for s in SYMBOLS)
    CONFIG_YAML.write_text(
        f"""# Sinh tự động bởi src/prepare_aariz.py
path: {YOLO_DIR.resolve()}
train: train/images
val: valid/images
test: test/images

kpt_shape: [{NUM_KPTS}, 3]
flip_idx: {list(range(NUM_KPTS))}  # không lật: phim sọ nghiêng luôn quay cùng một hướng
names:
  0: skull
kpt_names:
  0:
{kpt_names}
"""
    )


def draw_check(n: int, seed: int = 0) -> None:
    meta = pd.read_csv(META_CSV)
    gt = pd.read_csv(GT_CSV).set_index("id")
    out = DATA_DIR / "check"
    out.mkdir(parents=True, exist_ok=True)
    rows = meta.sample(min(n, len(meta)), random_state=seed)
    for _, r in rows.iterrows():
        img = cv2.cvtColor(cv2.imread(str(DATA_DIR.parent / r["image"])), cv2.COLOR_BGR2RGB)
        k = r["w"] / r["orig_w"]
        radius = max(3, int(img.shape[1] / 250))
        for s in SYMBOLS:
            x, y = gt.loc[r["id"], f"{s}_x"] * k, gt.loc[r["id"], f"{s}_y"] * k
            if np.isnan(x):
                continue
            color = (52, 211, 153) if s in SOFT_TISSUE else (96, 165, 250)
            cv2.circle(img, (int(x), int(y)), radius, color, -1)
            cv2.putText(img, s, (int(x) + radius + 2, int(y)), cv2.FONT_HERSHEY_SIMPLEX, radius / 6, (255, 255, 0), 1)
        cv2.imwrite(str(out / f"{r['split']}_{r['id']}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"Đã vẽ {len(rows)} ảnh kiểm tra vào {out}")


def already_prepared(n_raw: int) -> bool:
    """True nếu meta/landmarks/yolo đã khớp số ảnh raw (để bỏ qua khi data nằm trên Drive)."""
    if not (META_CSV.exists() and GT_CSV.exists() and CONFIG_YAML.exists()):
        return False
    try:
        meta = pd.read_csv(META_CSV)
    except Exception:
        return False
    if len(meta) != n_raw:
        return False
    for split in SPLITS:
        n_img = len(list((YOLO_DIR / split / "images").glob("*")))
        n_lbl = len(list((YOLO_DIR / split / "labels").glob("*.txt")))
        n_meta = int((meta["split"] == split).sum())
        if not (n_img == n_lbl == n_meta > 0):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-side", type=int, default=1536, help="Cạnh dài tối đa của ảnh lưu ra (pixel)")
    ap.add_argument("--pad", type=float, default=0.05, help="Nới bbox quanh 29 điểm, theo tỉ lệ kích thước bbox")
    ap.add_argument("--check", type=int, default=20, help="Số ảnh vẽ điểm để kiểm tra")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="Convert lại dù data/yolo đã có trên đĩa/Drive")
    args = ap.parse_args()

    mapping = pd.read_csv(RAW_DIR / "cephalogram_machine_mappings.csv").set_index("cephalogram_id")
    items = []
    for split in SPLITS:
        for sub in ("images", "labels"):
            (YOLO_DIR / split / sub).mkdir(parents=True, exist_ok=True)
        for img_path in sorted((RAW_DIR / split / "Cephalograms").iterdir()):
            if img_path.stem not in mapping.index:
                print(f"  bỏ qua {img_path.name}: không có trong cephalogram_machine_mappings.csv")
                continue
            items.append((split, img_path, mapping.loc[img_path.stem]))

    if not args.force and already_prepared(len(items)):
        print(f"Đã có data/yolo khớp {len(items)} ảnh raw, bỏ qua prepare. Dùng --force để convert lại.")
        write_yaml()  # cập nhật path tuyệt đối theo máy/Colab hiện tại
        if args.check and not list((DATA_DIR / "check").glob("*.jpg")):
            draw_check(args.check)
        return

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda it: process(it, args.max_side, args.pad), items))

    meta = pd.DataFrame([r["meta"] for r in results])
    meta.to_csv(META_CSV, index=False)
    gt = make_frame(meta["id"], np.stack([r["kpts"] for r in results]))
    gt.insert(1, "split", meta["split"])
    gt.to_csv(GT_CSV, index=False)
    write_yaml()

    print(meta.groupby("split").size().rename("số ảnh").to_string())
    print(meta.groupby(["machine", "pixel_size"]).size().rename("số ảnh").to_string())
    n_missing = int(np.isnan(np.stack([r["kpts"] for r in results])).any(-1).sum())
    print(f"Số điểm mốc thiếu nhãn: {n_missing}")
    if args.check:
        draw_check(args.check)


if __name__ == "__main__":
    random.seed(0)
    main()