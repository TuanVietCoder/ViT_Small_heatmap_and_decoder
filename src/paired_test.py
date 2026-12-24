# [KIỂM ĐỊNH] So sánh decoder A với E3+ theo từng ảnh test: Wilcoxon, bootstrap CI 95%, McNemar.
"""Kiểm định ghép cặp theo ảnh (n = 150 ảnh test): MRE từng ảnh của mô hình A so với baseline B.

  python src/paired_test.py --a refA_s{s}_ref --b vit_e3_geo100_s{s}_cent --seeds 1 2 3 --split test
Wilcoxon signed-rank (hai phía) + bootstrap 10.000 lần CI 95% của hiệu MRE; McNemar (nhị thức) cho SDR@2 theo điểm.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import RESULTS_DIR, align, load_gt, load_meta, pred_path, to_xy


def per_point_err(name, split):
    gt = load_gt(split)
    df = align(pd.read_csv(pred_path(name, split)), gt["id"])
    ps = load_meta().set_index("id").loc[list(gt["id"]), "pixel_size"].to_numpy()
    return np.linalg.norm(to_xy(df) - to_xy(gt), axis=-1) * ps[:, None], list(gt["id"])


def compare(ea, eb, rng, nboot=10000):
    ma, mb = ea.mean(1), eb.mean(1)
    d = ma - mb
    w = stats.wilcoxon(ma, mb)
    idx = rng.integers(0, len(d), (nboot, len(d)))
    bs = d[idx].mean(1)
    sa, sb = (ea <= 2), (eb <= 2)
    n01, n10 = int((~sa & sb).sum()), int((sa & ~sb).sum())  # A sai/B đúng, A đúng/B sai
    mc = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"MRE_A": float(ma.mean()), "MRE_B": float(mb.mean()), "diff_mean": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "wilcoxon_p": float(w.pvalue), "images_A_better": int((d < 0).sum()), "n_images": len(d),
            "SDR2_A": float(100 * sa.mean()), "SDR2_B": float(100 * sb.mean()),
            "points_A_fix": n10, "points_A_break": n01, "mcnemar_p": float(mc),
            "outl5_A": int((ea > 5).sum()), "outl5_B": int((eb > 5).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1]); ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res, EA, EB = {}, [], []
    for s in a.seeds:
        ea, _ = per_point_err(a.a.format(s=s), a.split); eb, _ = per_point_err(a.b.format(s=s), a.split)
        res[f"seed{s}"] = compare(ea, eb, rng); EA.append(ea); EB.append(eb)
    if len(a.seeds) > 1:
        res["mean_over_seeds"] = compare(np.mean(EA, 0), np.mean(EB, 0), rng)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    out = a.out or RESULTS_DIR / f"paired_{a.a.format(s='X')}_vs_{a.b.format(s='X')}_{a.split}.json"
    open(out, "w").write(json.dumps(res, indent=2, ensure_ascii=False))
    print("->", out)


if __name__ == "__main__":
    main()
