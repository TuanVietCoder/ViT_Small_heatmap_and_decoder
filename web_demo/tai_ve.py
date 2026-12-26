"""Kiểm tra trọng số và ảnh mẫu của web demo, thiếu thì tải về. app.py gọi file này trước khi mở server.

Trọng số lấy ở mục Releases của repo. Ảnh mẫu lấy từ bộ Aariz trên Figshare, chỉ đọc 13 ảnh cần dùng
trong file zip 2,1 GB. Đã có đủ thì không cần mạng.
"""
from __future__ import annotations

import hashlib
import http.client
import io
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "anh_mau"
RELEASES = "https://github.com/TuanVietCoder/ViT_Small_heatmap_and_decoder/releases"
WEIGHTS_URL = RELEASES + "/download/DecoderA_Release/decoderA.pt"
WEIGHTS_SHA256 = "aed3ca53f9753ad2b60bf5b793a52dbc06aa41e6fe77d768dbf818bbd172d736"
sys.path.insert(0, str(HERE.parent / "src"))

from common import make_frame  # noqa: E402
from download_aariz import FIGSHARE_URL, RemoteFile  # noqa: E402
from fetch_landmarks import ANNOTATORS, read_one  # noqa: E402

# Theo thứ tự trong danh sách của demo. Chỉ lấy ảnh valid và test, vì ảnh train thì mô hình đã học.
SAMPLES = [
    ("valid", "cks2ip8fq29zf0yufe0r67c79"),
    ("valid", "cks2ip8fq2a0o0yufhfuo7clg"),
    ("test", "cks2ip8fp29yl0yuf6ry9266i"),
    ("test", "cks2ip8fq29zp0yuf7cxd3bz2"),
    ("test", "cks2ip8g12auy0yufg7dscg3r"),
    ("test", "cl6wmcdba3jm7078v1r4f57sd"),
    ("test", "cl5lc0isd1298072u53z31emu"),
    ("test", "cl5lg05uc0172074kbu3r0s02"),
    ("test", "cl777aklx03ue076w3c6qdxbh"),
    ("test", "cl6cc2n563zhn07718obeej9s"),
    ("test", "cl6cc2n5c3zqj0771b9mufcmq"),
    ("test", "cks2ip8ft2aa90yuf097z2qmt"),
    ("test", "cks2ip8g12auj0yuf0ivx85x6"),
]
# Một ảnh loại IIIA và một ảnh IIIB, chọn sẵn để danh sách có đủ bốn loại
PICKED = {"cks2ip8ft2aa90yuf097z2qmt", "cks2ip8g12auj0yuf0ivx85x6"}


def fetch(zf: zipfile.ZipFile, out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    images = {Path(n).stem: n for n in zf.namelist() if "/Cephalograms/" in n and not n.endswith("/")}
    mapping = pd.read_csv(io.BytesIO(zf.read("Aariz/cephalogram_machine_mappings.csv"))).set_index("cephalogram_id")
    meta, points = [], []
    for i, (split, sid) in enumerate(SAMPLES, 1):
        info = zf.getinfo(images[sid])
        path = out / Path(info.filename).name
        if path.exists() and zlib.crc32(path.read_bytes()) == info.CRC:
            print(f"  {i}/{len(SAMPLES)} {path.name}: đã có")
        else:
            print(f"  {i}/{len(SAMPLES)} {path.name}: đang tải {info.compress_size / 1e6:.1f} MB", flush=True)
            path.write_bytes(zf.read(info))
        h, w = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE).shape
        row = mapping.loc[sid]
        meta.append({"id": sid, "split": split, "machine": row["machine"], "pixel_size": float(row["pixel_size"]),
                     "orig_w": w, "orig_h": h, "file": path.name, "chon_san": sid in PICKED})
        points.append(read_one(zf, split, sid))
    gt = make_frame([m["id"] for m in meta], np.stack(points))
    gt.insert(1, "split", [m["split"] for m in meta])
    gt.to_csv(out / "landmarks.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "meta.csv", index=False)


def has_samples(out: Path = OUT) -> bool:
    if not ((out / "meta.csv").exists() and (out / "landmarks.csv").exists()):
        return False
    files = pd.read_csv(out / "meta.csv").set_index("id")["file"]
    return all(sid in files.index and (out / files[sid]).exists() for _, sid in SAMPLES)


def get_samples(out: Path = OUT) -> None:
    print("Chưa đủ ảnh mẫu, đang lấy từ bộ Aariz trên Figshare...", flush=True)
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(FIGSHARE_URL), buffer_size=1 << 20)) as zf:
        fetch(zf, out)


def get_weights(path: Path, url: str = WEIGHTS_URL, sha256: str = WEIGHTS_SHA256) -> None:
    print("Chưa có trọng số decoder A, đang tải từ GitHub...", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")            # tải xong và đúng file thì mới đổi tên
    digest, done, shown = hashlib.sha256(), 0, 0
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if total and done * 10 // total > shown:
                    shown = done * 10 // total
                    print(f"  {shown * 10}% của {total / 1e6:.0f} MB", flush=True)
        if digest.hexdigest() != sha256:
            raise OSError("file tải về không đúng với decoderA.pt của nhóm")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def prepare(weights: Path | None, out: Path = OUT) -> None:
    """Tải những thứ còn thiếu. Lỗi thì chỉ báo, demo vẫn mở được với những gì đang có."""
    errors = (OSError, http.client.HTTPException, zipfile.BadZipFile)
    if weights is not None and not weights.exists():
        try:
            get_weights(weights)
        except errors as e:
            print(f"Không tải được trọng số ({e}).\n  Tải tay ở {RELEASES}\n  rồi chép vào {weights}", flush=True)
    if not has_samples(out):
        try:
            get_samples(out)
        except errors as e:
            print(f"Không tải được ảnh mẫu ({e}). Chạy lại app.py để tải tiếp.", flush=True)
