# [DỮ LIỆU - BƯỚC 0] Tải bộ Aariz từ Figshare về data/raw/Aariz.
"""Tải bộ dữ liệu Aariz từ Figshare vào data/raw/Aariz.

    python src/download_aariz.py               # tải đủ ~2.1 GB rồi giải nén
    python src/download_aariz.py --subset 20   # chỉ lấy 20 ảnh mỗi tập để chạy thử
"""

from __future__ import annotations

import argparse
import io
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from common import DATA_DIR, RAW_DIR, SPLITS

FIGSHARE_URL = "https://ndownloader.figshare.com/files/51041642"
ZIP_SIZE = 2_098_209_792


class RemoteFile(io.RawIOBase):
    """File chỉ đọc trên HTTP, mỗi lần đọc là một Range request.

    Figshare chuyển hướng sang URL S3 có chữ ký hết hạn sau vài phút, nên khi gặp 403 thì lấy lại URL.
    """

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        self._resolve()

    def _resolve(self) -> None:
        r = urllib.request.urlopen(urllib.request.Request(self.url, method="HEAD"))
        self.signed, self.size = r.geturl(), int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.signed, headers={"Range": f"bytes={self.pos}-{end}"})
                data = urllib.request.urlopen(req, timeout=60).read()
                break
            except urllib.error.HTTPError as e:
                if e.code != 403 or attempt == 2:
                    raise
                self._resolve()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def extract_subset(n_per_split: int, out_root: Path) -> None:
    zf = zipfile.ZipFile(io.BufferedReader(RemoteFile(FIGSHARE_URL), buffer_size=1 << 20))
    names = zf.namelist()
    wanted = ["Aariz/cephalogram_machine_mappings.csv", "Aariz/Readme.txt"]
    for split in SPLITS:
        images = sorted(n for n in names if n.startswith(f"Aariz/{split}/Cephalograms/") and not n.endswith("/"))
        for img in images[:n_per_split]:
            stem = Path(img).stem
            wanted.append(img)
            for sub in ("Cephalometric Landmarks/Senior Orthodontists", "Cephalometric Landmarks/Junior Orthodontists", "CVM Stages"):
                wanted.append(f"Aariz/{split}/Annotations/{sub}/{stem}.json")
    for i, name in enumerate(wanted, 1):
        target = out_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zf.read(name))
        if i % 20 == 0 or i == len(wanted):
            print(f"  {i}/{len(wanted)} file")


def download_full(out_root: Path, keep_zip: bool) -> None:
    zip_path = DATA_DIR / "raw" / "Aariz.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists() or zip_path.stat().st_size != ZIP_SIZE:
        print(f"Đang tải {FIGSHARE_URL} -> {zip_path}")
        with urllib.request.urlopen(FIGSHARE_URL) as r, open(zip_path, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 24)
    print("Đang giải nén...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_root)
    if not keep_zip:
        zip_path.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=0, help="Số ảnh mỗi tập; 0 = tải đủ")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()

    mapping = RAW_DIR / "cephalogram_machine_mappings.csv"
    n_train = len(list((RAW_DIR / "train" / "Cephalograms").glob("*"))) if (RAW_DIR / "train" / "Cephalograms").exists() else 0
    want_full = args.subset == 0
    if mapping.exists() and (not want_full or n_train >= 700):
        print(f"Đã có dữ liệu ở {RAW_DIR} ({n_train} ảnh train), bỏ qua.")
        return
    if mapping.exists() and want_full and n_train < 700:
        print(f"Phát hiện subset ({n_train} ảnh train). Xóa {RAW_DIR} rồi tải đủ 1.000 ảnh.")
        shutil.rmtree(RAW_DIR)

    out_root = RAW_DIR.parent
    if args.subset:
        extract_subset(args.subset, out_root)
    else:
        download_full(out_root, args.keep_zip)
    print(f"Xong: {RAW_DIR}")


if __name__ == "__main__":
    main()