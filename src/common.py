# [DÙNG CHUNG] Hằng số, đường dẫn, hàm đọc meta.csv / landmarks.csv. Mọi phần (E3, E3+, decoder A, CephViT) đều dùng.
"""Hằng số, đường dẫn và hàm dùng chung cho toàn bộ pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Một số op (torchvision nms) chưa có trên MPS ở các bản torch cũ; phải đặt trước khi import torch.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "Aariz"
YOLO_DIR = DATA_DIR / "yolo"
META_CSV = DATA_DIR / "meta.csv"
GT_CSV = DATA_DIR / "landmarks.csv"
CONFIG_YAML = ROOT / "configs" / "aariz-pose.yaml"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
RUNS_DIR = ROOT / "runs" / "pose"

SPLITS = ("train", "valid", "test")

# Thứ tự giống config.py của repo Aariz; nhãn JSON được map theo "symbol" nên không phụ thuộc thứ tự trong file.
LANDMARKS = [
    ("A", "A-point"),
    ("ANS", "Anterior Nasal Spine"),
    ("B", "B-point"),
    ("Me", "Menton"),
    ("N", "Nasion"),
    ("Or", "Orbitale"),
    ("Pog", "Pogonion"),
    ("PNS", "Posterior Nasal Spine"),
    ("Pn", "Pronasale"),
    ("R", "Ramus"),
    ("S", "Sella"),
    ("Ar", "Articulare"),
    ("Co", "Condylion"),
    ("Gn", "Gnathion"),
    ("Go", "Gonion"),
    ("Po", "Porion"),
    ("LPM", "Lower 2nd PM Cusp Tip"),
    ("LIT", "Lower Incisor Tip"),
    ("LMT", "Lower Molar Cusp Tip"),
    ("UPM", "Upper 2nd PM Cusp Tip"),
    ("UIA", "Upper Incisor Apex"),
    ("UIT", "Upper Incisor Tip"),
    ("UMT", "Upper Molar Cusp Tip"),
    ("LIA", "Lower Incisor Apex"),
    ("Li", "Labrale inferius"),
    ("Ls", "Labrale superius"),
    ("N`", "Soft Tissue Nasion"),
    ("Pog`", "Soft Tissue Pogonion"),
    ("Sn", "Subnasale"),
]
SYMBOLS = [s for s, _ in LANDMARKS]
NUM_KPTS = len(SYMBOLS)
IDX = {s: i for i, s in enumerate(SYMBOLS)}
S_IDX, N_IDX = IDX["S"], IDX["N"]
SOFT_TISSUE = {"Pn", "Li", "Ls", "N`", "Pog`", "Sn"}

SDR_THRESHOLDS = (2.0, 2.5, 3.0, 4.0)
OUTLIER_MM = 5.0


def xy_columns() -> list[str]:
    return [f"{s}_{a}" for s in SYMBOLS for a in ("x", "y")]


def conf_columns() -> list[str]:
    return [f"{s}_conf" for s in SYMBOLS]


def to_xy(df: pd.DataFrame) -> np.ndarray:
    """DataFrame dạng rộng -> mảng (n, 29, 2)."""
    return df[xy_columns()].to_numpy(dtype=np.float64).reshape(len(df), NUM_KPTS, 2)


def to_conf(df: pd.DataFrame) -> np.ndarray:
    cols = conf_columns()
    if not set(cols).issubset(df.columns):
        return np.ones((len(df), NUM_KPTS))
    return df[cols].to_numpy(dtype=np.float64)


def make_frame(ids, xy: np.ndarray, conf: np.ndarray | None = None) -> pd.DataFrame:
    df = pd.DataFrame(xy.reshape(len(ids), -1), columns=xy_columns())
    if conf is not None:
        df = pd.concat([df, pd.DataFrame(conf, columns=conf_columns())], axis=1)
    df.insert(0, "id", list(ids))
    return df


def load_meta() -> pd.DataFrame:
    return pd.read_csv(META_CSV)


def load_gt(split: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(GT_CSV)
    return df[df["split"] == split].reset_index(drop=True) if split else df


def pred_path(config: str, split: str) -> Path:
    return RESULTS_DIR / f"predictions_{config}_{split}.csv"


def align(df: pd.DataFrame, ids) -> pd.DataFrame:
    """Sắp xếp các dòng theo đúng thứ tự `ids`."""
    return df.set_index("id").loc[list(ids)].reset_index()


def sn_frame(kpts: np.ndarray):
    """Hệ quy chiếu S–N cho mảng (..., 29, 2): gốc tại S, trục x theo S→N, đơn vị |SN|.

    Trả về (local, origin, R, scale) với local = (kpts - origin) @ R.T / scale.
    """
    s = kpts[..., S_IDX, :]
    v = kpts[..., N_IDX, :] - s
    scale = np.linalg.norm(v, axis=-1)
    c, sn = v[..., 0] / scale, v[..., 1] / scale
    R = np.stack([np.stack([c, sn], -1), np.stack([-sn, c], -1)], -2)
    local = np.einsum("...ij,...kj->...ki", R, kpts - s[..., None, :]) / scale[..., None, None]
    return local, s, R, scale


def from_sn_frame(local: np.ndarray, origin: np.ndarray, R: np.ndarray, scale) -> np.ndarray:
    return np.einsum("...ji,...kj->...ki", R, local * np.asarray(scale)[..., None, None]) + origin[..., None, :]


class _NumpyJSON(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return super().default(o)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, cls=_NumpyJSON))


def load_json(path: Path):
    return json.loads(Path(path).read_text())


def pick_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
