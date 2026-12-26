"""Suy luận decoder A cho web demo. Dùng lại mô hình trong src/."""
from __future__ import annotations

import base64
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(100_000_000))  # phải đặt trước khi import cv2
import cv2
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
DATA = HERE / "anh_mau"  # tải bằng tai_ve.py
WEIGHTS = Path(os.environ.get("CEPH_WEIGHTS", HERE / "trong_so" / "decoderA.pt"))
sys.path.insert(0, str(SRC))

from common import LANDMARKS, NUM_KPTS, SOFT_TISSUE, SYMBOLS, xy_columns  # noqa: E402

RAW_SIDE = 1536  # prepare_aariz.py --max-side
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Ý nghĩa điểm mốc, theo Bảng 2.1 của báo cáo
MEANING = {
    "A": "Điểm A (lõm xương hàm trên)",
    "ANS": "Gai mũi trước",
    "B": "Điểm B (lõm xương hàm dưới)",
    "Me": "Điểm thấp nhất cằm",
    "N": "Điểm mũi – trán",
    "Or": "Điểm thấp nhất bờ ổ mắt",
    "Pog": "Điểm nhô nhất cằm xương",
    "PNS": "Gai mũi sau",
    "Pn": "Đỉnh mũi (mô mềm)",
    "R": "Điểm trên cành lên xương hàm dưới",
    "S": "Tâm hố yên",
    "Ar": "Giao điểm nền sọ – lồi cầu",
    "Co": "Đỉnh lồi cầu",
    "Gn": "Điểm giữa Pog và Me",
    "Go": "Góc hàm",
    "Po": "Đỉnh ống tai ngoài",
    "LPM": "Đỉnh múi răng cối nhỏ 2 dưới",
    "LIT": "Rìa cắn răng cửa dưới",
    "LMT": "Đỉnh múi răng cối lớn dưới",
    "UPM": "Đỉnh múi răng cối nhỏ 2 trên",
    "UIA": "Chóp chân răng cửa trên",
    "UIT": "Rìa cắn răng cửa trên",
    "UMT": "Đỉnh múi răng cối lớn trên",
    "LIA": "Chóp chân răng cửa dưới",
    "Li": "Điểm nhô nhất môi dưới",
    "Ls": "Điểm nhô nhất môi trên",
    "N`": "Điểm mũi – trán mô mềm",
    "Pog`": "Điểm nhô nhất cằm mô mềm",
    "Sn": "Điểm dưới mũi",
}


class DemoError(Exception):
    """Lỗi hiện thẳng cho người dùng."""


def read_gray(data: bytes) -> np.ndarray:
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    except cv2.error as e:
        raise DemoError("Không xử lý được ảnh này. Ảnh có thể quá lớn (tối đa 100 triệu pixel) hoặc bị hỏng.") from e
    if img is None:
        raise DemoError("Không đọc được file này. Hãy dùng ảnh PNG hoặc JPG.")
    if min(img.shape) < 64:
        raise DemoError("Ảnh quá nhỏ, mỗi cạnh cần ít nhất 64 pixel.")
    return img


def shrink(img: np.ndarray) -> np.ndarray:
    """Như prepare_aariz.py: cạnh dài tối đa 1536, lưu JPEG 95."""
    h, w = img.shape
    s = min(1.0, RAW_SIDE / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_GRAYSCALE)


def to_tensor(stored: np.ndarray, imgsz: int):
    """Như CephHeatmapDS (không tăng cường). Tránh torch.from_numpy vì torch cũ không đi cùng numpy 2."""
    import torch
    g = cv2.resize(stored, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    x = torch.frombuffer(bytearray(g.tobytes()), dtype=torch.uint8).reshape(1, imgsz, imgsz).float() / 255.0
    return ((x.repeat(3, 1, 1) - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None])[None]


def angles(k: np.ndarray) -> dict:
    """SNA, SNB, ANB = SNA - SNB (cùng công thức phan_tich/analysis_cell.py). Điểm thiếu cho ra None."""
    S, N, A, B = (k[SYMBOLS.index(s)] for s in "SNAB")

    def a(p, q, r):
        u, v = p - q, r - q
        d = np.linalg.norm(u) * np.linalg.norm(v)
        return float(np.degrees(np.arccos(np.clip(u @ v / d, -1, 1)))) if d > 0 else float("nan")

    sna, snb = a(S, N, A), a(S, N, B)
    return {n: (v if np.isfinite(v) else None) for n, v in (("SNA", sna), ("SNB", snb), ("ANB", sna - snb))}


def to_gray(f, low=.01, gamma=1.0):
    """Bản đồ đặc trưng -> ảnh 0-255; kéo giãn theo phân vị cho dễ nhìn."""
    import torch
    q = torch.quantile(f.flatten(1), torch.tensor([low, .995]), dim=1)[:, :, None, None]
    return ((f - q[0]) / (q[1] - q[0] + 1e-9)).clamp(0, 1).pow(gamma).mul(255).round().byte()


def feature_maps(tok, f4, f2, p0) -> dict:
    """tok (C,g,g): token ViT; f4, f2 (C,n,n): đặc trưng decoder heatmap và nhánh CNN; p0 (K,2): điểm thô theo ô lưới heatmap.
    Trả về độ giống (cosine) của mọi token với token chứa từng điểm, và độ lớn đặc trưng (chuẩn L2 trên các kênh)."""
    import torch
    g = tok.shape[-1]
    at = (p0 * g / f4.shape[-1]).floor().long().clamp(0, g - 1)                # ô (cột, hàng) của token chứa điểm
    t = tok / tok.norm(dim=0, keepdim=True).clamp_min(1e-9)
    return {"grid": g, "token": at.tolist(), "sim": to_gray(torch.einsum("ck,cyx->kyx", t[:, at[:, 1], at[:, 0]], t), low=.5),
            "f4": to_gray(f4.norm(dim=0)[None])[0], "f2": to_gray(f2.norm(dim=0)[None], gamma=.5)[0]}


class Model:
    """Nạp checkpoint một lần; tự nạp lại khi file thay đổi."""

    def __init__(self, weights: Path = WEIGHTS, device: str | None = None):
        self.weights, self.want, self.lock = Path(weights), device, threading.Lock()
        self.net = self.meta = self.device = self.stamp = None

    def available(self) -> bool:
        return self.weights.is_file()

    def _load(self):
        import torch
        from refine_a import ARCH_A, VitRefineA
        st = self.weights.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        if self.net is not None and stamp == self.stamp:
            return
        self.net = None
        try:
            ck = torch.load(self.weights, map_location="cpu", weights_only=True)
            m = ck["meta"]
            arch = m.get("arch")
        except Exception as e:
            raise DemoError(f"Không đọc được trọng số {self.weights.name}; file có thể bị hỏng hoặc không phải của decoder A.") from e
        if arch != ARCH_A:
            raise DemoError(f"Trọng số này là của mô hình khác ({arch}), không phải decoder A.")
        try:
            c = m["cfg"]
            net = VitRefineA(m["model_name"], m["imgsz"], pretrained=False, stages=c["stages"], radii=tuple(c["radii"]),
                             d=c["d"], m=c["m"], use_mm=c["use_mm"], fixed_cell_mm=c.get("fixed_cell_mm", 0.45))
            net.load_state_dict(ck["state_dict"])
        except Exception as e:
            raise DemoError("Trọng số không khớp với kiến trúc decoder A.") from e
        dev = self.want or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.net, self.meta, self.device, self.stamp = net.to(dev).eval(), m, dev, stamp

    def run(self, img: np.ndarray, pixel_size: float) -> dict:
        if not self.available():
            raise DemoError("Chưa có trọng số của decoder A nên chưa chạy được mô hình. "
                            "Hãy chép file decoderA.pt vào thư mục web_demo/trong_so.")
        import torch
        with self.lock, torch.inference_mode():
            self._load()
            net, sz = self.net, self.meta["imgsz"]
            h, w = img.shape
            t0 = time.perf_counter()
            x = to_tensor(shrink(img), sz)
            t1 = time.perf_counter()
            cell = torch.tensor([[pixel_size * w / net.hm, pixel_size * h / net.hm]], dtype=torch.float32)
            keep, up, stem = {}, net.decoder["up"], net.decoder["stem"]
            hooks = [up.register_forward_hook(lambda m, i, o: keep.update(tok=i[0], f4=o)), stem.register_forward_hook(lambda m, i, o: keep.update(f2=o))]
            try:
                heat, p0, conf, outs, _ = net(x.to(self.device), cell.to(self.device))
            finally:
                for hook in hooks:
                    hook.remove()
            pts = torch.stack([p0[0].float()] + [p[0].float() for p, _ in outs]).cpu()
            b = outs[-1][1][0].float().clamp(-3, 3).exp().cpu().tolist()
            conf = conf[0].float().cpu().tolist()
            peak = heat[0].float().flatten(1).argmax(-1).cpu().tolist()          # ô sáng nhất, tâm cửa sổ 7 x 7
            hm = (heat[0].float().clamp(0, 1) * 255).round().byte().cpu()
            t2 = time.perf_counter()
            f = feature_maps(*(keep[k][0].float().cpu() for k in ("tok", "f4", "f2")), p0[0].float().cpu())
        # ô lưới -> pixel ảnh gốc (decode_to_orig)
        pts = np.array(pts.tolist()) * np.array([w / net.hm, h / net.hm])
        sprite = np.frombuffer(bytes(hm.flatten().tolist()), np.uint8).reshape(NUM_KPTS * net.hm, net.hm)
        gray = lambda a: np.frombuffer(bytes(a.flatten().tolist()), np.uint8).reshape(-1, a.shape[-1])
        return {"grid": f["grid"], "token": f["token"], "sim_png": data_url(".png", gray(f["sim"])), "f4_map": gray(f["f4"]), "f2_map": gray(f["f2"]),
                "stages": pts, "conf": conf, "peak": [[k % net.hm, k // net.hm] for k in peak], "b_mm": b, "radii": list(net.radii), "hm_size": net.hm,
                "heat_png": data_url(".png", sprite), "device": self.device,
                "ms": {"tien_xu_ly": (t1 - t0) * 1e3, "mo_hinh": (t2 - t1) * 1e3}}


def data_url(ext: str, img: np.ndarray) -> str:
    kind = "png" if ext == ".png" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(cv2.imencode(ext, img)[1]).decode()


class Samples:
    """Ảnh mẫu do tai_ve.py tải về, kèm nhãn trung bình của hai bác sĩ."""

    def __init__(self, data: Path = DATA):
        self.rows, self.gt = {}, None
        if not ((data / "meta.csv").exists() and (data / "landmarks.csv").exists()):
            return
        self.gt = pd.read_csv(data / "landmarks.csv").set_index("id")
        for r in pd.read_csv(data / "meta.csv").to_dict("records"):
            if (data / r["file"]).exists():
                self.rows[r["id"]] = {"id": r["id"], "split": r["split"], "machine": r["machine"], "pixel_size": r["pixel_size"],
                                      "chon_san": r["chon_san"], "path": data / r["file"]}

    def list(self):
        return [{k: v for k, v in r.items() if k != "path"} for r in self.rows.values()]

    def get(self, sid: str):
        if sid not in self.rows:
            raise DemoError("Không có ảnh mẫu này.")
        r = self.rows[sid]
        return r["path"].read_bytes(), self.gt.loc[sid, xy_columns()].to_numpy(np.float64).reshape(NUM_KPTS, 2), r


def clean(a: np.ndarray):
    return [[None if not np.isfinite(v) else round(float(v), 3) for v in p] for p in a]


# Máy chụp có dải tên bệnh nhân ở mép dưới -> dải che bắt đầu từ tỉ lệ chiều cao này
NAME_STRIP = {"ART Plus": .943, "Smart3D": .92}


def hide_name(img: np.ndarray, machine: str | None) -> np.ndarray:
    """Che dải tên bệnh nhân trên ảnh mẫu Aariz. Chỉ dùng cho ảnh hiển thị, không dùng cho mô hình."""
    if machine not in NAME_STRIP:
        return img
    h, w = img.shape
    out = img.copy()
    out[int(h * NAME_STRIP[machine]):, int(w * .16):int(w * .86)] = 0
    return out


# Phân loại lệch hàm từ ba góc. Bài CephViT không nêu ngưỡng góc nên đây là quy ước của demo:
# ANB 0-4 độ là loại I, trên 4 là II, dưới 0 là III; loại III chia theo hàm lệch nhiều hơn so với chuẩn Steiner (SNA 82, SNB 80).
ANB_I, SNA_0, SNB_0 = (0.0, 4.0), 82.0, 80.0


def skeletal(a: dict) -> str | None:
    if a["ANB"] is None:
        return None
    if a["ANB"] > ANB_I[1]:
        return "II"
    if a["ANB"] >= ANB_I[0]:
        return "I"
    return "IIIA" if SNA_0 - a["SNA"] >= a["SNB"] - SNB_0 else "IIIB"


def analyse(model: Model, img: np.ndarray, pixel_size: float, gt: np.ndarray | None,
            machine: str | None = None) -> dict:
    out = {"w": img.shape[1], "h": img.shape[0], "pixel_size": pixel_size, "image": data_url(".jpg", shrink(hide_name(img, machine))),
           "gt": None if gt is None else clean(gt), "gt_angles": None if gt is None else angles(gt),
           "gt_class": None if gt is None else skeletal(angles(gt)), "model": None,
           "co_trong_so": model.available()}
    if gt is not None and not model.available():
        return out  # chưa có trọng số: chỉ trả nhãn bác sĩ, không có kết quả mô hình
    r = model.run(img, pixel_size)
    for k in ("f4", "f2"):          # bản đồ CNN vẫn còn vết tên bệnh nhân nên cũng phải che
        r[k + "_png"] = data_url(".png", cv2.applyColorMap(hide_name(r.pop(k + "_map"), machine), cv2.COLORMAP_INFERNO))
    st = r.pop("stages")
    r["stages"], r["angles"] = [clean(p) for p in st], [angles(p) for p in st]
    r["class"] = skeletal(r["angles"][-1])
    if gt is not None:
        e = np.linalg.norm(st - gt, axis=-1) * pixel_size
        r["err_mm"] = [[None if not np.isfinite(v) else round(float(v), 3) for v in q] for q in e]
        r["mre"] = [None if not np.isfinite(q).any() else float(np.nanmean(q)) for q in e]
    out["model"] = r
    return out


def landmarks():
    return [{"sym": s.replace("`", "'"), "name": n, "vi": MEANING[s], "soft": s in SOFT_TISSUE} for s, n in LANDMARKS]
