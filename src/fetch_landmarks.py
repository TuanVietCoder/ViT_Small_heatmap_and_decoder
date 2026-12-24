# [DỮ LIỆU - TUỲ CHỌN] Chỉ dùng khi đã có meta.csv nhưng thiếu landmarks.csv.
"""Tải lại nhãn Aariz (JSON) từ Figshare theo id trong data/meta.csv — không cần tải ảnh.

Dùng khi máy local đã có predictions + meta từ Colab nhưng thiếu landmarks.csv đầy đủ.

    python src/fetch_landmarks.py
    -> data/landmarks.csv
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA_DIR, GT_CSV, META_CSV, NUM_KPTS, RAW_DIR, SPLITS, SYMBOLS, make_frame
from download_aariz import FIGSHARE_URL, RemoteFile

ANNOTATORS = ("Senior Orthodontists", "Junior Orthodontists")


def read_one(zf: zipfile.ZipFile, split: str, stem: str) -> np.ndarray:
    points = []
    for who in ANNOTATORS:
        name = f"Aariz/{split}/Annotations/Cephalometric Landmarks/{who}/{stem}.json"
        try:
            data = json.loads(zf.read(name))
        except KeyError:
            continue
        arr = np.full((NUM_KPTS, 2), np.nan)
        for lm in data["landmarks"]:
            if lm["symbol"] in SYMBOLS:
                arr[SYMBOLS.index(lm["symbol"])] = (lm["value"]["x"], lm["value"]["y"])
        points.append(arr)
    if not points:
        raise FileNotFoundError(stem)
    return np.nanmean(np.stack(points), axis=0)


def main() -> None:
    meta = pd.read_csv(META_CSV)
    print(f"Đang mở Figshare zip (stream) cho {len(meta)} ảnh...")
    zf = zipfile.ZipFile(io.BufferedReader(RemoteFile(FIGSHARE_URL), buffer_size=1 << 20))
    rows_xy, ids, splits = [], [], []
    for i, r in meta.iterrows():
        kpts = read_one(zf, r["split"], r["id"])
        rows_xy.append(kpts)
        ids.append(r["id"])
        splits.append(r["split"])
        if (i + 1) % 50 == 0 or i + 1 == len(meta):
            print(f"  {i + 1}/{len(meta)}")
    gt = make_frame(ids, np.stack(rows_xy))
    gt.insert(1, "split", splits)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    gt.to_csv(GT_CSV, index=False)
    print(f"-> {GT_CSV} ({len(gt)} ảnh)")
    # Giữ bản raw annotations tối thiểu nếu chưa có mapping
    mapping_src = "Aariz/cephalogram_machine_mappings.csv"
    if not (RAW_DIR / "cephalogram_machine_mappings.csv").exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        (RAW_DIR / "cephalogram_machine_mappings.csv").write_bytes(zf.read(mapping_src))


if __name__ == "__main__":
    main()