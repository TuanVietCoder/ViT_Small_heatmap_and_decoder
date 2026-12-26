"""Đóng gói bản demo chạy trong trình duyệt để đưa lên GitHub Pages.

    python web_demo/pages/dong_goi.py --out _site
    python -m http.server 8080 -d _site

Lệnh này đổi decoderA.pt sang ONNX (32 bit, không nén), so toạ độ với PyTorch, rồi gom cùng giao diện và thư viện.
Ảnh mẫu không nằm trong gói: mau.json chỉ ghi vị trí của ảnh trong file zip trên Figshare, trình duyệt tự tải về.
Tạo lại mau.json khi đổi danh sách ảnh mẫu: python web_demo/pages/dong_goi.py --cap-nhat-mau
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
sys.path.insert(0, str(DEMO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import pipeline as P  # noqa: E402
import tai_ve  # noqa: E402

NPM = "https://registry.npmjs.org/"
# địa chỉ, sha512 công bố trên npm, {file trong gói: tên khi đăng}
LIBS = [
    (NPM + "onnxruntime-web/-/onnxruntime-web-1.31.1.tgz",
     "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw==",
     {"dist/ort.webgpu.min.js": "ort.webgpu.min.js",
      "dist/ort-wasm-simd-threaded.asyncify.mjs": "ort-wasm-simd-threaded.asyncify.mjs",
      "dist/ort-wasm-simd-threaded.asyncify.wasm": "ort-wasm-simd-threaded.asyncify.wasm"}),
    (NPM + "@techstark/opencv-js/-/opencv-js-5.0.0-release.1.tgz",
     "PIm+eB0MFtieXoNC2GRao0dv/02sehG+Nv2nSW5D6pQm6J/4WqvDHm0RyoqOmGYQm67jdGiaOdIeTShCY3PIUg==",
     {"dist/opencv.js": "opencv.js", "LICENSE": "opencv.LICENSE"}),
]
MARK = ".goi-demo-decoder-a"          # chỉ thư mục có file này mới được xoá để đóng gói lại
PAGE = ("index.html", "app.js", "style.css", "cau_noi.js", "xu_ly.js", "tinh_toan.js", "cau_hinh.json", ".nojekyll", MARK)
OUTPUTS = ["heat", "p0", "conf", "p1", "p2", "p3", "logb", "tok", "f4", "f2"]
MAX_DIFF = 0.01  # ô lưới heatmap


def export_onnx(model: P.Model, path: Path) -> None:
    """Ghi file ONNX, dừng nếu toạ độ lệch bản PyTorch."""
    import onnxruntime
    import torch

    model._load()
    net, n = model.net, model.meta["imgsz"]

    class Wrapper(torch.nn.Module):
        """Trả thêm các đặc trưng mà demo cần vẽ, lấy cùng chỗ với Model.run()."""

        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x, cell):
            keep, dec = {}, self.net.decoder
            hooks = [dec["up"].register_forward_hook(lambda m, i, o: keep.update(tok=i[0], f4=o)),
                     dec["stem"].register_forward_hook(lambda m, i, o: keep.update(f2=o))]
            heat, p0, conf, outs, _ = self.net(x, cell)
            for h in hooks:
                h.remove()
            return (heat, p0, conf, *(p for p, _ in outs), outs[-1][1], keep["tok"], keep["f4"], keep["f2"])

    wrapper = Wrapper().eval()
    yy, xx = np.mgrid[0:n, 0:n]         # ảnh giả có sáng tối và cạnh
    fake = 127 + 60 * np.sin(xx / 37) * np.cos(yy / 53) + 60 * ((xx - n * .45) ** 2 + (yy - n * .5) ** 2 < (n * .33) ** 2)
    x, cell = P.to_tensor(fake.astype(np.uint8), n), torch.tensor([[1.05, 1.15]])
    # khi bật tính gradient, PyTorch không dùng đường chạy tắt của MultiheadAttention (ONNX không có phép này)
    with torch.enable_grad():
        torch.onnx.export(wrapper, (x, cell), str(path), opset_version=17, input_names=["x", "cell"], output_names=OUTPUTS)
    with torch.inference_mode():
        want = dict(zip(OUTPUTS, wrapper(x, cell)))
    sess = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {k: np.array(v.tolist(), np.float32) for k, v in (("x", x), ("cell", cell))}
    got = dict(zip(OUTPUTS, sess.run(None, feed)))
    diff = max(float(np.abs(got[k] - np.array(want[k].tolist())).max()) for k in ("p0", "p1", "p2", "p3"))
    print(f"ONNX: {path.stat().st_size / 1e6:.0f} MB, toạ độ lệch PyTorch nhiều nhất {diff:.6f} ô lưới")
    check_diff(diff)


def check_diff(diff: float) -> None:
    if not diff <= MAX_DIFF:            # viết thế này để NaN cũng bị chặn
        raise SystemExit("Toạ độ ONNX lệch quá ngưỡng, không đóng gói.")


def get_libs(out: Path) -> None:
    out.mkdir(parents=True)
    for url, sha512, files in LIBS:
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        if base64.b64encode(hashlib.sha512(data).digest()).decode() != sha512:
            raise SystemExit(f"{url} không đúng mã kiểm tra.")
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for src, name in files.items():
                (out / name).write_bytes(tar.extractfile("package/" + src).read())


def make_config(model: P.Model, onnx: Path, samples: dict) -> dict:
    """Mọi hằng số lấy từ pipeline.py để hai bản không lệch nhau."""
    keys = ("id", "split", "machine", "pixel_size", "chon_san")
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_INFERNO)[0, :, ::-1]
    rule = {"anb": P.ANB_I, "sna": P.SNA_0, "snb": P.SNB_0}
    return {
        "trang_thai": {"co_trong_so": True, "anh_mau": [{k: a[k] for k in keys} for a in samples["anh"]],
                       "diem_moc": P.landmarks(), "quy_tac": rule},
        "mau": samples, "quy_tac": rule, "ky_hieu": P.SYMBOLS, "dai_ten": P.NAME_STRIP,
        "raw_side": P.RAW_SIDE, "mean": P.MEAN, "std": P.STD,
        "imgsz": model.meta["imgsz"], "hm": model.net.hm, "radii": list(model.net.radii),
        "bang_mau": lut.tolist(), "mo_hinh": {"file": onnx.name, "size": onnx.stat().st_size},
    }


def check_files(out: Path, onnx: str) -> None:
    """Gói này công khai nên chỉ được có đúng các file đã liệt kê, không có ảnh hay nhãn của bệnh nhân."""
    allowed = {*PAGE, onnx, *("thu_vien/" + n for _, _, files in LIBS for n in files.values())}
    extra = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} ^ allowed
    if extra:
        raise SystemExit(f"Gói thừa hoặc thiếu file: {sorted(extra)}")


def build(out: Path, model: P.Model) -> None:
    if out.exists() and any(out.iterdir()) and not (out / MARK).exists():
        raise SystemExit(f"{out} đang có file khác, hãy chọn thư mục trống.")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for f in (MARK, ".nojekyll"):       # ghi đầu tiên, để lần đóng gói dở dang vẫn nhận ra được
        (out / f).touch()
    tmp = out / "tam.onnx"
    export_onnx(model, tmp)
    onnx = tmp.rename(out / f"decoderA-{hashlib.sha256(tmp.read_bytes()).hexdigest()[:8]}.onnx")
    get_libs(out / "thu_vien")
    for f in ("app.js", "style.css"):
        shutil.copy(DEMO / "static" / f, out)
    for f in ("cau_noi.js", "xu_ly.js", "tinh_toan.js"):
        shutil.copy(HERE / f, out)
    html = (DEMO / "static" / "index.html").read_text(encoding="utf-8")
    tag = '<script src="app.js"></script>'
    if html.count(tag) != 1:
        raise SystemExit("index.html đã đổi, cần sửa lại chỗ chèn cau_noi.js.")
    (out / "index.html").write_text(html.replace(tag, '<script src="cau_noi.js"></script>\n    ' + tag), encoding="utf-8")
    samples = json.loads((HERE / "mau.json").read_text(encoding="utf-8"))
    (out / "cau_hinh.json").write_text(json.dumps(make_config(model, onnx, samples), ensure_ascii=False), encoding="utf-8")
    check_files(out, onnx.name)
    print(f"Đã đóng gói vào {out}, tổng {sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6:.0f} MB")


def update_samples() -> None:
    """Ghi vị trí của ảnh mẫu và nhãn trong file zip trên Figshare."""
    remote = tai_ve.RemoteFile(tai_ve.FIGSHARE_URL)
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as zf:
        names = {Path(n).stem: n for n in zf.namelist() if "/Cephalograms/" in n and not n.endswith("/")}
        machines = P.pd.read_csv(io.BytesIO(zf.read("Aariz/cephalogram_machine_mappings.csv"))).set_index("cephalogram_id")

        def place(name):
            i = zf.getinfo(name)
            zf.fp.seek(i.header_offset)
            head = zf.fp.read(30)       # độ dài tên và phần phụ nằm ở byte 26-29 của đầu mục
            at = i.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
            return {"at": at, "size": i.compress_size, "deflate": i.compress_type == zipfile.ZIP_DEFLATED, "crc": i.CRC}

        rows = []
        for split, sid in tai_ve.SAMPLES:
            labels = [f"Aariz/{split}/Annotations/Cephalometric Landmarks/{w}/{sid}.json" for w in tai_ve.ANNOTATORS]
            rows.append({"id": sid, "split": split, "machine": machines.loc[sid, "machine"],
                         "pixel_size": float(machines.loc[sid, "pixel_size"]), "chon_san": sid in tai_ve.PICKED,
                         "file": place(names[sid]), "nhan": [place(n) for n in labels if n in zf.NameToInfo]})
    text = ",\n    ".join(json.dumps(r, ensure_ascii=False) for r in rows)
    (HERE / "mau.json").write_text(f'{{\n  "url": "{tai_ve.FIGSHARE_URL}",\n  "anh": [\n    {text}\n  ]\n}}\n', encoding="utf-8")
    print(f"Đã ghi {len(rows)} ảnh vào mau.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("_site"))
    ap.add_argument("--cap-nhat-mau", action="store_true")
    a = ap.parse_args()
    if a.cap_nhat_mau:
        update_samples()
    else:
        if not P.WEIGHTS.exists():
            tai_ve.get_weights(P.WEIGHTS)
        build(a.out, P.Model(device="cpu"))
