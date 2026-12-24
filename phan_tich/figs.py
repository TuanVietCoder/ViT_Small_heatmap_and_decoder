# [PHÂN TÍCH] Vẽ các hình kết quả của báo cáo: Hình 2.1 và Hình 4.1 đến 4.8, đánh số giống báo cáo.
# Đầu vào: results/report_analysis.json (do analysis_cell.py tạo; bản đã tính sẵn nằm ở ket_qua_log/report_analysis.json)
# và, riêng Hình 2.1, 4.8, ảnh test ghi ở khoá test/example/id trong data/yolo/test/images. Chạy từ thư mục gốc dự án.
# Các sơ đồ minh hoạ (Hình 2.2, 3.1, 3.2) được vẽ riêng, không sinh từ mã này; Hình 3.1 có ở docs/kien_truc.png.
import json, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MultipleLocator
from PIL import Image

CO = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ('Liberation Serif', 'Times New Roman') if f in CO), 'DejaVu Serif')   # phông có dấu tiếng Việt sẵn trên máy
plt.rcParams.update({'font.family': FONT, 'mathtext.fontset': 'stix', 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True, 'grid.color': '#e6e6e6', 'savefig.dpi': 200})
SRC = next(p for p in ('results/report_analysis.json', 'ket_qua_log/report_analysis.json') if os.path.exists(p))
O = json.load(open(SRC)); T = O['test']
SYM = ['A','ANS','B','Me','N','Or','Pog','PNS','Pn','R','S','Ar','Co','Gn','Go','Po','LPM','LIT','LMT','UPM','UIA','UIT','UMT','LIA','Li','Ls',"N'","Pog'",'Sn']
D = 'results/figures/'; os.makedirs(D, exist_ok=True)
CB, CA, CG, CN = '#7a7a7a', '#1f5fa8', '#c0392b', '#e08e0b'   # E3+, decoder A, GT, ablation


def so(nd): return FuncFormatter(lambda v, _: f'{v:.{nd}f}'.replace('.', ',').replace('-', '−'))   # dấu phẩy thập phân
def vn(v, nd=3): return f'{v:.{nd}f}'.replace('.', ',').replace('-', '−')
def nghin(n): return f'{n:,}'.replace(',', '.')
def luu(ten): plt.tight_layout(); plt.savefig(D + ten, bbox_inches='tight'); plt.close()


# ---------- Hình 4.1: SDR theo ngưỡng (test)
th = np.arange(0.25, 6.01, 0.25)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(th, T['base']['cdf'], c=CB, lw=1.8, label='Baseline E3+ (TB 3 seed)')
ax.plot(th, T['refA']['cdf'], c=CA, lw=1.8, label='Decoder A (TB 3 seed)')
ax.scatter([2, 2.5, 3, 4], [82.1, 87.9, 92.0, 95.7], marker='s', s=40, c='#2e8b57', zorder=5, label='CephViT [4] (số công bố)')
ax.set_xlabel('Ngưỡng t (mm)'); ax.set_ylabel('SDR@t (%)'); ax.set_xlim(0, 6); ax.set_ylim(0, 100)
ax.grid(); ax.legend(frameon=False, loc='lower right'); luu('h41_sdr.png')

# ---------- Hình 4.2: đường học trên tập valid (seed 1)
C = O['curves']; b, rc, r = C['vit_e3_geo100_s1']['val_cent'], C['refA_s1']['val_cent'], C['refA_s1']['val_ref']
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(b, c=CB, lw=1.4, label='Baseline E3+ (trọng tâm)')
ax.plot(rc, c='#5b8fd0', lw=1.1, ls='--', label='Decoder A: nhánh thô $p^0$')
ax.plot(r, c=CA, lw=1.9, label='Decoder A: sau tinh chỉnh $p_3$')
ax.set_ylim(1.05, 1.6); ax.set_xlim(0, 100); ax.set_xlabel('Epoch'); ax.set_ylabel('MRE tập valid (mm)')
ax.yaxis.set_major_locator(MultipleLocator(0.1)); ax.yaxis.set_major_formatter(so(1)); ax.grid(); ax.legend(frameon=False); luu('h42_curves.png')

# ---------- Hình 4.3: MRE từng ảnh
b, r = np.array(T['base']['per_img_mre']), np.array(T['refA']['per_img_mre']); d = r - b
fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.7))
ax = axs[0]; ax.scatter(b, r, s=14, c=np.where(r < b, CA, CG), alpha=0.8); m = 3.2
ax.plot([0, m], [0, m], 'k--', lw=0.8); ax.set_xlim(0, m); ax.set_ylim(0, m); ax.grid()
ax.xaxis.set_major_locator(MultipleLocator(0.5)); ax.yaxis.set_major_locator(MultipleLocator(0.5)); ax.xaxis.set_major_formatter(so(1)); ax.yaxis.set_major_formatter(so(1))
ax.set_xlabel('MRE baseline E3+ (mm)'); ax.set_ylabel('MRE decoder A (mm)'); ax.text(0.15, 2.95, f'{(r < b).sum()}/150 ảnh tốt hơn (xanh)', fontsize=11)
ax = axs[1]; ax.hist(d, bins=np.arange(-0.35, 0.3, 0.025), color=CA, alpha=0.85, edgecolor='white')
ax.axvline(0, c='k', lw=1); ax.axvline(d.mean(), c=CG, lw=1.2, ls='--'); ax.set_ylim(0, 29); ax.grid()
ax.text(d.mean() - 0.01, 27, f'TB {vn(d.mean())} mm', ha='right', fontsize=11, color=CG); ax.xaxis.set_major_formatter(so(1))
ax.set_xlabel('Hiệu MRE theo ảnh: A − baseline (mm)'); ax.set_ylabel('Số ảnh'); luu('h43_per_image.png')

# ---------- Hình 4.4: MRE từng điểm mốc
b, r = np.array(T['base']['per_lm_mre']), np.array(T['refA']['per_lm_mre']); o = np.argsort(-b); y = np.arange(29)
fig, ax = plt.subplots(figsize=(6.6, 7.2))
ax.barh(y - 0.2, b[o], 0.38, color=CB, label='Baseline E3+'); ax.barh(y + 0.2, r[o], 0.38, color=CA, label='Decoder A')
ax.set_yticks(y); ax.set_yticklabels([SYM[i] for i in o]); ax.set_ylim(28.7, -0.7); ax.xaxis.set_major_locator(MultipleLocator(0.5)); ax.xaxis.set_major_formatter(so(1))
ax.set_xlabel('MRE tập test (mm), TB 3 seed'); ax.grid(axis='x'); ax.legend(frameon=False, loc='lower right'); luu('h44_per_landmark.png')

# ---------- Hình 4.5: theo máy chụp
devs = list(T['base']['dev']); lab = [f"{k}\n(n={T['base']['dev'][k][2]})" for k in devs]; x = np.arange(len(devs))
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9))
for j, (ax, ttl) in enumerate(zip(axs, ['MRE (mm)', 'Số điểm sai > 5 mm'])):
    ax.bar(x - 0.2, [T['base']['dev'][k][j] for k in devs], 0.4, color=CB, label='Baseline E3+')
    ax.bar(x + 0.2, [T['refA']['dev'][k][j] for k in devs], 0.4, color=CA, label='Decoder A')
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8, rotation=30, ha='right'); ax.set_ylabel(ttl); ax.grid(axis='y')
axs[0].yaxis.set_major_formatter(so(1)); axs[0].legend(frameon=False, fontsize=9, loc='upper left'); axs[0].set_ylim(0, 2.35); luu('h45_device.png')

# ---------- Hình 4.6: mức giảm sai số của tầng tinh chỉnh theo sai số ban đầu
g = T['refine']['gain_by_bin']
fig, ax = plt.subplots(figsize=(6.8, 3.4)); ax.bar(range(6), [v[3] for v in g], color=CA)
for i, v in enumerate(g): ax.text(i, v[3] + 0.002, f'n = {nghin(v[2])}', ha='center', fontsize=9.5)
ax.set_xticks(range(6)); ax.set_xticklabels(['0–1', '1–2', '2–3', '3–5', '5–10', '>10']); ax.set_ylim(0, 0.128)
ax.yaxis.set_major_formatter(so(2)); ax.set_xlabel('Sai số của toạ độ thô $p^0$ (mm)'); ax.set_ylabel('Mức giảm sai số TB (mm)'); ax.grid(axis='y'); luu('h46_refine_gain.png')

# ---------- Hình 4.7: ablation (seed 1), lấy từ ket_qua_log/*_metrics.json
K = 'ket_qua_log/'; mre = lambda f, sp, k: json.load(open(K + f + '_metrics.json'))[sp][k]['MRE']
run = [('E3+', 'e3geo100_s1', 'cent', CB), ('A bỏ khử nhiễu', 'refA_nodn_s1', 'ref', CN), ('A không theo mm', 'refA_nomm105_s1', 'ref', CN), ('Decoder A\nđầy đủ', 'refA_s1', 'ref', CA)]
fig, ax = plt.subplots(figsize=(6.8, 3.7))
for i, (_, f, k, c) in enumerate(run):
    t, v = mre(f, 'test', k), mre(f, 'valid', k)
    ax.plot([i - 0.13, i + 0.13], [t, v], c='#c4c4c4', lw=1, zorder=1)
    ax.plot(i - 0.13, t, 'o', c=c, ms=8); ax.plot(i + 0.13, v, 's', mfc='white', mec=c, mew=1.8, ms=8)
    ax.text(i - 0.2, t, vn(t), ha='right', va='center', fontsize=10.5); ax.text(i + 0.2, v, vn(v), ha='left', va='center', fontsize=10.5)
ax.plot([], [], 'o', c=CB, ms=8, label='test'); ax.plot([], [], 's', mfc='white', mec=CB, mew=1.8, ms=8, label='valid')
ax.set_xlim(-0.6, 3.6); ax.set_ylim(1.09, 1.215); ax.set_xticks(range(4)); ax.set_xticklabels([z[0] for z in run]); ax.set_yticks([1.10, 1.13, 1.16, 1.19])
ax.yaxis.set_major_formatter(so(2)); ax.set_ylabel('MRE (mm), seed 1'); ax.grid(axis='y'); ax.legend(frameon=False, loc='upper right')
ax.text(0.02, 0.04, '↓ thấp hơn = tốt hơn', transform=ax.transAxes, color='#777', fontsize=10, family='DejaVu Serif'); luu('h47_ablation.png')

# ---------- Hình 2.1 và 4.8: cần ảnh X-quang của bộ Aariz (không đưa lên kho mã)
ex = T['example']; img = f"data/yolo/test/images/{ex['id']}.jpg"
if not os.path.exists(img):
    print('Bỏ qua Hình 2.1 và 4.8: chưa có', img)
else:
    im = Image.open(img).convert('L')
    import pandas as pd
    m = pd.read_csv('data/meta.csv').set_index('id').loc[ex['id']]; s = np.array([im.size[0] / m.orig_w, im.size[1] / m.orig_h])
    gt, bb, ra = (np.array(ex[k]) * s for k in ('gt', 'base', 'refA')); W = im.size[0]
    fig, ax = plt.subplots(figsize=(6.2, 7.0)); ax.imshow(im, cmap='gray'); ax.axis('off')
    ax.scatter(gt[:, 0], gt[:, 1], s=14, c='#ff4040', edgecolors='white', linewidths=0.4)
    for (px, py), n in zip(gt, SYM): ax.annotate(n, (px, py), xytext=(4, -4), textcoords='offset points', color='#ffe680', fontsize=6.5)
    lo, hi = gt.min(0), gt.max(0); pad = 0.12 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(hi[1] + pad, lo[1] - pad); luu('h21_landmarks.png')
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, names, ttl in ((axs[0], ['UIA', 'A', 'ANS', 'Sn', 'Ls', 'Li', 'UIT', 'LIT', 'UMT', 'LMT', 'UPM', 'LPM'], 'Vùng răng cửa – môi'), (axs[1], ['Po', 'Co', 'Ar', 'PNS', 'R'], 'Vùng Porion – lồi cầu – PNS')):
        q = gt[[SYM.index(n) for n in names]]; c0 = (q.min(0) + q.max(0)) / 2; h = 0.62 * max((q.max(0) - q.min(0))[1] * 1.4, (q.max(0) - q.min(0))[0])
        x0, x1, y0, y1 = c0[0] - h, c0[0] + h, c0[1] + h / 1.4, c0[1] - h / 1.4
        ax.imshow(im, cmap='gray'); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.axis('off'); ax.set_title(ttl, fontsize=11)
        ax.scatter(gt[:, 0], gt[:, 1], s=36, facecolors='none', edgecolors=CG, linewidths=1.5, label='GT')
        ax.scatter(bb[:, 0], bb[:, 1], s=26, marker='x', c='#f1c40f', linewidths=1.4, label='Baseline E3+')
        ax.scatter(ra[:, 0], ra[:, 1], s=30, marker='+', c='#3fa9f5', linewidths=1.6, label='Decoder A')
        for n in names:
            px, py = gt[SYM.index(n)]; ax.annotate(n, (px, py), xytext=(-12, -14) if n in ('LMT', 'LPM') else (6, 6), textcoords='offset points', color='white', fontsize=7.5)
        L = 5 / ex['pixel_size'] * s[0]; xe, ye = x1 - 0.05 * 2 * h, y0 - 0.04 * 2 * h
        ax.plot([xe - L, xe], [ye, ye], c='white', lw=2.5); ax.text(xe - L / 2, ye - 0.02 * 2 * h, '5 mm', color='white', fontsize=8.5, ha='center')
    axs[0].legend(loc='lower left', fontsize=8.5, framealpha=0.75); luu('h48_example.png')
print('Đã vẽ', sorted(os.listdir(D)))
