"""Đo thời gian suy luận của E3+ và decoder A (mục 3.9), in phiên bản thư viện (mục 4.1).

Chạy từ thư mục gốc, cần GPU (báo cáo dùng Tesla T4):  python phan_tich/do_toc_do.py
Không cần dữ liệu hay checkpoint: thời gian phụ thuộc vào kiến trúc nên dùng trọng số ngẫu nhiên.
Mỗi lần đo: 3 vòng xen kẽ hai mô hình, mỗi vòng bỏ 20 lượt khởi động rồi lấy 100 lượt (n = 300), batch 1,
gồm bước giải mã, không gồm đọc và thu nhỏ ảnh. Kết quả dùng trong báo cáo: ket_qua_log/do_toc_do_T4.txt
"""
import os
import platform
import sys
import time

import cv2
import numpy as np
import timm
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import refine_a as R
import train_vit_heatmap as T

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Python", platform.python_version(), "| PyTorch", torch.__version__, "| CUDA", torch.version.cuda,
      "| timm", timm.__version__, "| OpenCV", cv2.__version__)
print("Thiết bị:", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU (chỉ để chạy thử, không so với báo cáo)")

torch.set_grad_enabled(False)
e3 = T.VitHeatmap("vit_small_patch16_224", 768, 29, pretrained=False).eval().to(dev)
a = R.VitRefineA(pretrained=False).eval().to(dev)
x = torch.randn(1, 3, 768, 768, device=dev)
cell = torch.tensor([[1.05, 1.05]], device=dev)
models = {"E3+": lambda: T.soft_argmax_2d(e3(x).float(), 7)[0],
          "Decoder A": lambda: a(x, cell)[3][-1][0]}


def now():
    if dev == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


lan_do, vong, warm, n = (2, 3, 20, 100) if dev == "cuda" else (1, 1, 1, 3)
for lan in range(1, lan_do + 1):
    print("--- Lần đo", lan)
    for amp in ((True, False) if dev == "cuda" else (False,)):
        times = {k: [] for k in models}
        for _ in range(vong):
            for name, f in models.items():
                with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                    for i in range(warm + n):
                        t = now()
                        f()
                        dt = (now() - t) * 1000
                        if i >= warm:
                            times[name].append(dt)
        for name, v in times.items():
            print("AMP   " if amp else "32 bit", name.ljust(10), "trung vị %.1f ms | TB %.1f | SD %.1f | p95 %.1f | n = %d"
                  % (np.median(v), np.mean(v), np.std(v), np.percentile(v, 95), len(v)))
