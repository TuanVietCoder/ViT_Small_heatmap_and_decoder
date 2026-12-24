# [E3+ - PHỤ TRỢ] Chỉ giữ vì train_vit_ms2.py import file này. E3+ KHÔNG dùng mô hình (E8) trong file này.
"""Decoder E8 do nhóm tự thiết kế: ViT-S đa mức + nhánh chi tiết stride 4 + đầu offset dưới ô lưới.

Gồm 3 thành phần (so với E3 = ViT + 2 ConvTranspose):
  1. Hợp nhất đa mức: lấy token của nhiều khối ViT (nông -> sâu), chuẩn hoá riêng từng mức, chiếu 1x1,
     nối lại rồi mới giải mã (E3 chỉ dùng khối cuối).
  2. Nhánh chi tiết: CNN nhỏ trực tiếp từ ảnh (stride 4) nối vào đặc trưng đã giải mã, bổ sung biên xương
     mà ViT patch 16 làm mất.
  3. Đầu offset: mỗi điểm mốc dự đoán thêm (dx, dy) trong ô lưới stride 4 (đơn vị ô); loss tính ra mm
     bằng kích thước điểm ảnh của từng ảnh (xem train_vit_ms.py).
Đầu ra: heatmap (B,K,H,W) và offset (B,2K,H,W).
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    import timm
except ImportError as e:  # pragma: no cover
    raise SystemExit("Cần timm: pip install timm") from e

NUM_KPTS = 29
ARCH_MS = "vit_ms_offset_s4"


def gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


class VitMS(nn.Module):
    def __init__(self, model_name: str = "vit_small_patch16_224", imgsz: int = 768, n_kpts: int = NUM_KPTS,
                 dec_ch: int = 256, levels: tuple = (2, 5, 8, 11), lvl_ch: int = 128, stem_ch: int = 64,
                 pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0, img_size=imgsz)
        dim = self.backbone.num_features
        depth = len(self.backbone.blocks)
        self.levels = tuple(l for l in levels if l < depth)
        self.grid, self.hm = imgsz // 16, imgsz // 4
        self.n_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
        self.n_kpts = n_kpts
        self.cfg = dict(dec_ch=dec_ch, levels=self.levels, lvl_ch=lvl_ch, stem_ch=stem_ch)
        self._buf: dict[int, torch.Tensor] = {}
        for l in self.levels:
            self.backbone.blocks[l].register_forward_hook(self._hook(l))

        d = nn.ModuleDict()
        d["lvl_norm"] = nn.ModuleList([nn.LayerNorm(dim) for _ in self.levels])
        d["lvl_proj"] = nn.ModuleList([nn.Linear(dim, lvl_ch) for _ in self.levels])
        d["fuse"] = nn.Sequential(nn.Conv2d(lvl_ch * len(self.levels), dim, 1, bias=False), gn(dim), nn.ReLU(inplace=True))
        d["up"] = nn.Sequential(
            nn.ConvTranspose2d(dim, dec_ch, 4, 2, 1, bias=False), gn(dec_ch), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(dec_ch, dec_ch, 4, 2, 1, bias=False), gn(dec_ch), nn.ReLU(inplace=True),
        )
        d["stem"] = nn.Sequential(  # ảnh -> stride 4
            nn.Conv2d(3, stem_ch // 2, 3, 2, 1, bias=False), gn(stem_ch // 2), nn.ReLU(inplace=True),
            nn.Conv2d(stem_ch // 2, stem_ch, 3, 2, 1, bias=False), gn(stem_ch), nn.ReLU(inplace=True),
        )
        d["merge"] = nn.Sequential(nn.Conv2d(dec_ch + stem_ch, dec_ch, 3, 1, 1, bias=False), gn(dec_ch), nn.ReLU(inplace=True))
        d["heat"] = nn.Conv2d(dec_ch, n_kpts, 1)
        d["off"] = nn.Conv2d(dec_ch, 2 * n_kpts, 1)
        nn.init.zeros_(d["off"].weight)
        nn.init.zeros_(d["off"].bias)
        self.decoder = d
        self.final = nn.Identity()

    def _hook(self, l: int):
        def f(_m, _i, out):
            self._buf[l] = out
        return f

    def forward(self, x):
        self._buf.clear()
        feats = self.backbone.forward_features(x)
        b = feats.shape[0]
        d = self.decoder
        maps = []
        for i, l in enumerate(self.levels):
            t = self._buf[l][:, self.n_prefix:, :]
            if t.shape[1] != self.grid * self.grid:
                raise RuntimeError(f"Số token {t.shape[1]} khác lưới {self.grid}x{self.grid}")
            t = d["lvl_proj"][i](d["lvl_norm"][i](t))
            maps.append(t.transpose(1, 2).reshape(b, -1, self.grid, self.grid))
        f = d["up"](d["fuse"](torch.cat(maps, 1)))
        f = d["merge"](torch.cat([f, d["stem"](x)], 1))
        return d["heat"](f), d["off"](f)


def selftest() -> None:
    net = VitMS(imgsz=224, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    h, o = net(x)
    assert h.shape == (2, NUM_KPTS, 56, 56) and o.shape == (2, 2 * NUM_KPTS, 56, 56), (h.shape, o.shape)
    (h.pow(2).mean() + o.abs().mean() + h.mean()).backward()
    head = {id(p) for p in list(net.decoder.parameters())}
    back = {id(p) for p in net.backbone.parameters()}
    assert head | back == {id(p) for p in net.parameters()} and not head & back
    print("OK", tuple(h.shape), tuple(o.shape), f"head {sum(p.numel() for p in net.decoder.parameters())/1e6:.2f}M")


if __name__ == "__main__":
    selftest()
