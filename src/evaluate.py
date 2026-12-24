# [DÙNG CHUNG - CHẤM ĐIỂM] Tính MRE, SD, SDR@2/2.5/3/4 mm, số điểm sai > 5 mm. Mọi phần đều dùng.
"""Bước 6 · Chấm điểm: MRE ± SD, SDR, số outlier > 5 mm và Outlier Reduction Rate.

    python src/evaluate.py --split test --configs baseline geo1b geo1a
    -> results/metrics_summary_test.csv, results/per_landmark_test.csv, results/errors_test.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import (
    OUTLIER_MM,
    RESULTS_DIR,
    SDR_THRESHOLDS,
    SYMBOLS,
    align,
    load_gt,
    load_meta,
    pred_path,
    to_xy,
)

# Số liệu công bố, chỉ để đối chiếu (không chạy lại).
REFERENCES = [
    {
        "config": "ResNet-50 regression (MDPI 2025, trích dẫn)",
        "MRE": 1.25, "SD": np.nan, "SDR@2.0": 81.5, "SDR@2.5": np.nan, "SDR@3.0": np.nan, "SDR@4.0": np.nan,
    },
    {
        "config": "Khan et al. 2025, baseline Aariz (trích dẫn, val+test)",
        "MRE": 1.69, "SD": 3.36, "SDR@2.0": 81.18, "SDR@2.5": 87.28, "SDR@3.0": 90.82, "SDR@4.0": 94.82,
    },
]


def radial_errors(pred: pd.DataFrame, split: str) -> tuple[list[str], np.ndarray]:
    """Sai số Euclid (mm) dạng (n_ảnh, 29), theo thứ tự ảnh của ground-truth."""
    gt = load_gt(split)
    ids = gt["id"].tolist()
    missing = set(ids) - set(pred["id"])
    if missing:
        raise ValueError(f"Thiếu dự đoán cho {len(missing)} ảnh của tập {split}")
    pix = load_meta().set_index("id").loc[ids, "pixel_size"].to_numpy()
    err = np.linalg.norm(to_xy(align(pred, ids)) - to_xy(gt), axis=-1) * pix[:, None]
    return ids, err


def summarize(err: np.ndarray) -> dict:
    e = err[~np.isnan(err)]
    out = {"MRE": e.mean(), "SD": e.std()}
    for t in SDR_THRESHOLDS:
        out[f"SDR@{t}"] = (e <= t).mean() * 100
    out["n_outlier"] = int((e > OUTLIER_MM).sum())
    out["outlier_%"] = (e > OUTLIER_MM).mean() * 100
    out["n_points"] = int(e.size)
    return out


def mre(pred: pd.DataFrame, split: str) -> float:
    return float(np.nanmean(radial_errors(pred, split)[1]))


def evaluate(configs: list[str], split: str):
    rows, per_lm, long = [], {}, []
    for cfg in configs:
        path = pred_path(cfg, split)
        if not path.exists():
            print(f"  bỏ qua {cfg}: chưa có {path.name}")
            continue
        ids, err = radial_errors(pd.read_csv(path), split)
        rows.append({"config": cfg, **summarize(err)})
        per_lm[cfg] = np.nanmean(err, axis=0)
        df = pd.DataFrame(err, columns=SYMBOLS)
        df.insert(0, "id", ids)
        df.insert(0, "config", cfg)
        long.append(df)
    if not rows:
        raise SystemExit("Không có file dự đoán nào để chấm.")
    summary = pd.DataFrame(rows)
    base = summary.iloc[0]["n_outlier"]
    summary["outlier_reduction_%"] = (base - summary["n_outlier"]) / base * 100 if base else np.nan
    per_landmark = pd.DataFrame(per_lm, index=SYMBOLS).rename_axis("landmark")
    return summary, per_landmark, pd.concat(long, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--configs", nargs="+", default=["baseline", "geo1b", "geo1a"],
                    help="Cấu hình đầu tiên là mốc để tính Outlier Reduction Rate")
    args = ap.parse_args()

    summary, per_landmark, errors = evaluate(args.configs, args.split)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / f"metrics_summary_{args.split}.csv", index=False)
    per_landmark.to_csv(RESULTS_DIR / f"per_landmark_{args.split}.csv")
    errors.to_csv(RESULTS_DIR / f"errors_{args.split}.csv", index=False)

    table = pd.concat([summary, pd.DataFrame(REFERENCES)], ignore_index=True)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        print(f"\nTập {args.split}:\n{table}")


if __name__ == "__main__":
    main()
