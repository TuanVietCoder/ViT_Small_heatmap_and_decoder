# [DECODER A - ĐÓNG GÓP CỦA NHÓM] Kiến trúc decoder A: CNN nông F2, 3 tầng tinh chỉnh, self-attention 29 điểm,
# loss Laplace theo mm, nhiễu cho huấn luyện khử nhiễu.
"""Đề xuất A (decoder do nhóm thiết kế): heatmap thô + tinh chỉnh lặp theo mm + khử nhiễu cấu hình giải phẫu.

Nhánh thô: giữ đúng decoder E3 (2 ConvTranspose -> heatmap stride 4) để so công bằng với baseline E3+.
Nhánh tinh chỉnh (mới):
  * 29 query điểm mốc, khởi tạo = embedding điểm mốc + đặc trưng lấy mẫu tại toạ độ thô p0;
  * T tầng; mỗi tầng: query dự đoán M điểm lấy mẫu quanh p_t, bán kính tính theo mm vật lý của từng ảnh
    (r_t = 6 -> 3 -> 1.5 mm), lấy mẫu song tuyến trên F4 (stride 4) và F2 (nhánh CNN stride 2 từ ảnh);
    self-attention giữa 29 query (ngữ cảnh giải phẫu); dự đoán Δ (mm) và log b (độ bất định Laplace);
  * huấn luyện thêm một nhóm query khử nhiễu: khởi tạo từ GT bị nhiễu (Gauss 1–3 mm, 20% "nhảy sai" 5–15 mm)
    để dạy decoder sửa lỗi nhận nhầm. Nhóm này chạy riêng (không rò thông tin sang query thật), chỉ khi train.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import train_vit_heatmap as T
from common import NUM_KPTS

ARCH_A = "vit_refine_a_s4"


def gn(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


def local_centroid(heat, win=7):
    """Toạ độ thô (ô lưới) bằng trọng tâm 7x7 quanh đỉnh — như E3; không lan gradient."""
    with torch.no_grad():
        xy, conf = T.soft_argmax_2d(heat.detach().float(), win)
    return xy, conf


class GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s):
        ctx.s = s
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.s, None


class RefineStage(nn.Module):
    def __init__(self, d=256, c4=128, c2=64, m=8, heads=8):
        super().__init__()
        self.m = m
        self.off = nn.Linear(d, 2 * m)          # điểm lấy mẫu (chuẩn hoá, nhân bán kính mm)
        nn.init.zeros_(self.off.weight)
        with torch.no_grad():                    # khởi tạo vòng tròn bán kính 0.5
            ang = torch.arange(m) * 2 * math.pi / m
            self.off.bias.copy_(torch.stack([ang.cos(), ang.sin()], -1).flatten() * 0.5)
        self.samp = nn.Sequential(nn.Linear((c4 + c2) * (m + 1), d), nn.ReLU(inplace=True), nn.Linear(d, d))
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.n3 = nn.LayerNorm(d)
        self.delta = nn.Linear(d, 3)             # (dx, dy) theo bán kính + log b (mm)
        nn.init.zeros_(self.delta.weight); nn.init.zeros_(self.delta.bias)


class VitRefineA(nn.Module):
    def __init__(self, model_name="vit_small_patch16_224", imgsz=768, n_kpts=NUM_KPTS, pretrained=True,
                 stages=3, radii=(6.0, 3.0, 1.5), d=256, m=8, feat_grad=0.1, use_mm=True,
                 fixed_cell_mm=1.05):
        super().__init__()
        e = T.VitHeatmap(model_name, imgsz, n_kpts, pretrained=pretrained)
        self.backbone, self.n_prefix, self.grid, self.hm = e.backbone, e.n_prefix, e.grid, e.hm
        self.n_kpts, self.radii, self.feat_grad, self.use_mm = n_kpts, tuple(radii[:stages]), feat_grad, use_mm
        # Ablation --no-mm: bán kính đổi sang ô lưới bằng MỘT kích thước ô chung (mm/ô) cho mọi ảnh,
        # thay vì kích thước ô thật của từng ảnh. 1,05 mm/ô ~ kích thước ô trung bình trên tập train
        # (192 ô, stride 4). Bản cũ dùng 0,45 (đặt nhầm, bán kính lớn gấp ~2,3 lần).
        self.fixed_cell_mm = float(fixed_cell_mm)
        self.cfg = dict(stages=stages, radii=list(radii[:stages]), d=d, m=m, feat_grad=feat_grad, use_mm=use_mm,
                        fixed_cell_mm=self.fixed_cell_mm)
        dec = nn.ModuleDict()
        dec["up"] = e.decoder                     # giống E3
        dec["final"] = e.final
        dec["p4"] = nn.Conv2d(256, 128, 1)
        dec["stem"] = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), gn(32), nn.ReLU(inplace=True),
                                    nn.Conv2d(32, 64, 3, 1, 1, bias=False), gn(64), nn.ReLU(inplace=True))
        dec["emb"] = nn.Embedding(n_kpts, d)
        dec["init"] = nn.Linear(128 + 64, d)
        dec["stages"] = nn.ModuleList([RefineStage(d, 128, 64, m) for _ in self.radii])
        self.decoder = dec

    # ---- đặc trưng
    def features(self, x):
        tok = self.backbone.forward_features(x)[:, self.n_prefix:, :]
        b, n, c = tok.shape
        tok = tok.transpose(1, 2).reshape(b, c, self.grid, self.grid)
        f4 = self.decoder["up"](tok)
        heat = self.decoder["final"](f4)
        f4r = GradScale.apply(f4, self.feat_grad)
        return heat, self.decoder["p4"](f4r), self.decoder["stem"](x)

    def sample(self, f4, f2, pts):
        """pts (B,K,P,2) theo ô lưới stride 4 -> (B,K,P,C4+C2)."""
        h4 = f4.shape[-1]
        g4 = pts / (h4 - 1) * 2 - 1
        g2 = (pts * 2) / (f2.shape[-1] - 1) * 2 - 1
        s4 = F.grid_sample(f4, g4.float().to(f4.dtype), align_corners=True)       # (B,C,K,P)
        s2 = F.grid_sample(f2, g2.float().to(f2.dtype), align_corners=True)
        return torch.cat([s4, s2], 1).permute(0, 2, 3, 1)

    def refine(self, f4, f2, p0, cell_mm):
        """p0 (B,K,2) ô lưới; cell_mm (B,2) mm mỗi ô. Trả về list [(p_t, logb_t)] sau mỗi tầng."""
        b, k, _ = p0.shape
        dec = self.decoder
        mm2cell = (1.0 / cell_mm)[:, None, :] if self.use_mm else torch.full_like(cell_mm, 1 / self.fixed_cell_mm)[:, None, :]
        q = dec["emb"].weight[None].expand(b, -1, -1) + dec["init"](self.sample(f4, f2, p0[:, :, None]).squeeze(2))
        p, outs = p0.detach(), []
        for st, r in zip(dec["stages"], self.radii):
            o = torch.tanh(st.off(q)).view(b, k, st.m, 2) * r                    # mm
            pts = torch.cat([p[:, :, None], p[:, :, None] + o * mm2cell[:, :, None]], 2)
            q = q + st.samp(self.sample(f4, f2, pts).flatten(2))
            h = st.n1(q)
            q = q + st.attn(h, h, h, need_weights=False)[0]
            q = q + st.ffn(st.n2(q))
            dl = st.delta(st.n3(q))
            dmm = torch.tanh(dl[..., :2]) * r                                     # bước tối đa r mm
            p_new = p + dmm * mm2cell
            outs.append((p_new, dl[..., 2]))
            p = p_new.detach()
        return outs

    def forward(self, x, cell_mm, gt=None, noise=None):
        heat, f4, f2 = self.features(x)
        p0, conf = local_centroid(heat)
        outs = self.refine(f4, f2, p0, cell_mm)
        dn = self.refine(f4, f2, noise, cell_mm) if noise is not None else None
        return heat, p0, conf, outs, dn


def laplace_nll_mm(p, logb, gt, cell_mm):
    """NLL Laplace theo mm: |e|/b + log b (b = exp(logb)), bỏ điểm không hợp lệ (NaN)."""
    ok = torch.isfinite(gt).all(-1)
    g = torch.where(ok[..., None], gt, p.detach())
    e = torch.sqrt((((p - g) * cell_mm[:, None, :]) ** 2).sum(-1) + 1e-6)
    logb = logb.clamp(-3, 3)
    l = e * torch.exp(-logb) + logb
    return (l * ok).sum() / ok.sum().clamp(min=1), (e * ok).sum() / ok.sum().clamp(min=1)


def make_noise(gt, cell_mm, p_jump=0.2):
    """GT (ô) + nhiễu: 80% Gauss σ∈[1,3] mm, 20% nhảy 5–15 mm theo hướng ngẫu nhiên."""
    b, k, _ = gt.shape
    dev = gt.device
    sig = torch.empty(b, k, 1, device=dev).uniform_(1, 3)
    n = torch.randn(b, k, 2, device=dev) * sig
    jump = torch.rand(b, k, device=dev) < p_jump
    ang = torch.rand(b, k, device=dev) * 2 * math.pi
    rad = torch.empty(b, k, device=dev).uniform_(5, 15)
    nj = torch.stack([ang.cos(), ang.sin()], -1) * rad[..., None]
    n = torch.where(jump[..., None], nj, n)
    g = torch.where(torch.isfinite(gt), gt, torch.zeros_like(gt))
    return g + n / cell_mm[:, None, :]


def selftest():
    net = VitRefineA(imgsz=224, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    cm = torch.tensor([[1.6, 1.6], [1.8, 1.7]])
    gt = torch.rand(2, NUM_KPTS, 2) * 55
    gt[0, 3] = float("nan")
    heat, p0, conf, outs, dn = net(x, cm, noise=make_noise(gt, cm))
    assert heat.shape == (2, NUM_KPTS, 56, 56) and len(outs) == 3 and outs[-1][0].shape == (2, NUM_KPTS, 2)
    l = sum(laplace_nll_mm(p, lb, gt, cm)[0] for p, lb in outs + dn) + heat.pow(2).mean()
    l.backward()
    head = {id(p) for p in net.decoder.parameters()}
    back = {id(p) for p in net.backbone.parameters()}
    assert head | back == {id(p) for p in net.parameters()} and not head & back
    g = [p.grad is not None for p in net.decoder["stages"][0].parameters()]
    assert all(g), "tầng tinh chỉnh không nhận gradient"
    print("OK refine_a", tuple(heat.shape), f"decoder {sum(p.numel() for p in net.decoder.parameters())/1e6:.2f}M")


if __name__ == "__main__":
    selftest()
