# [PHÂN TÍCH] Vẽ các hình trong báo cáo từ results/report_analysis.json.
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from PIL import Image

plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 11, 'axes.titlesize': 12,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200})
O = json.load(open('results/report_analysis.json'))
T, V = O['test'], O['valid']
SYM = ['A','ANS','B','Me','N','Or','Pog','PNS','Pn','R','S','Ar','Co','Gn','Go','Po','LPM','LIT','LMT','UPM','UIA','UIT','UMT','LIA','Li','Ls',"N'","Pog'",'Sn']
D = 'results/figures/'
import os; os.makedirs(D, exist_ok=True)
CB, CA, CG, CN = '#7a7a7a', '#1f5fa8', '#c0392b', '#e08e0b'   # baseline, decoder A, GT, ablation

# ---------- Hình 2.1: 29 điểm mốc trên ảnh ví dụ
ex = T['example']; im = Image.open('results/figures/example.jpg')
sx = im.size[0] / 2092; sy = im.size[1] / 1937
gt = np.array(ex['gt']) * [sx, sy]
fig, ax = plt.subplots(figsize=(6.2, 5.8))
ax.imshow(im, cmap='gray'); ax.axis('off')
ax.scatter(gt[:, 0], gt[:, 1], s=14, c='#ff4040', edgecolors='white', linewidths=0.4)
for (x, y), s in zip(gt, SYM):
    ax.annotate(s, (x, y), xytext=(4, -4), textcoords='offset points', color='#ffe680', fontsize=6.5)
ax.set_xlim(650, 1420); ax.set_ylim(1250, 380)
plt.tight_layout(); plt.savefig(D + 'h21_landmarks.png', bbox_inches='tight'); plt.close()

# ---------- Hình 2.2: thang đo
fig, ax = plt.subplots(figsize=(6.4, 3.1)); ax.set_aspect('equal'); ax.axis('off')
for r, lab, c, a in [(5, '5 mm (điểm sai lớn)', '#c0392b', 35), (4, '4 mm', '#888', 55), (3, '3 mm', '#888', 72), (2.5, '2,5 mm', '#888', 95), (2, '2 mm', '#1f5fa8', 120)]:
    ax.add_patch(Circle((0, 0), r, fill=False, ls='--' if r != 2 else '-', ec=c, lw=1.1))
    t = np.radians(a)
    if r in (2, 5): ax.text(r * np.cos(t), r * np.sin(t) + 0.15, lab, fontsize=8.5, color=c, ha='center', va='bottom')
ax.plot(0, 0, 'o', c=CG, ms=7); ax.text(-0.2, -0.75, 'điểm thật', ha='right', fontsize=9, color=CG)
ax.plot(1.3, -0.9, 'x', c=CA, ms=8, mew=2); ax.annotate('', (1.3, -0.9), (0, 0), arrowprops=dict(arrowstyle='<->', color='k', lw=0.8))
ax.text(0.5, -0.2, 'd', fontsize=11, style='italic'); ax.text(1.5, -1.6, 'điểm dự đoán', fontsize=9, color=CA)
ax.set_xlim(-5.6, 9.6); ax.set_ylim(-5.4, 5.4)
ax.text(5.6, 2.4, 'MRE = trung bình d (mm)', fontsize=10)
ax.text(5.6, 1.2, 'SDR@t = tỉ lệ điểm có d ≤ t', fontsize=10)
ax.text(5.6, 0.0, 'Điểm sai lớn: d > 5 mm', fontsize=10)
ax.text(5.6, -1.2, 'd tính bằng mm theo kích thước', fontsize=10)
ax.text(5.6, -2.1, 'điểm ảnh của từng ảnh', fontsize=10)
ax.text(5.6, -3.4, 'Vòng nét đứt xám: 2,5; 3; 4 mm (ngưỡng SDR)', fontsize=9, color='#666')
plt.savefig(D + 'h22_metrics.png', bbox_inches='tight'); plt.close()

# ---------- helper vẽ khối
def box(ax, x, y, w, h, text, fc='#eef3fb', ec='#1f5fa8', fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', wrap=True)
def arr(ax, a, b, c='k', ls='-'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.0, ls=ls))

# ---------- Hình 3.1: kiến trúc tổng thể
fig, ax = plt.subplots(figsize=(8.6, 4.6)); ax.axis('off'); ax.set_xlim(0, 17.2); ax.set_ylim(0, 9.2)
box(ax, 0.1, 3.8, 1.9, 1.6, 'Ảnh X-quang\n768×768', fc='#f4f4f4', ec='#555')
box(ax, 2.6, 3.4, 2.4, 2.4, 'ViT-Small\n(timm)\n12 khối\n48×48 token', fc='#f4f4f4', ec='#555')
box(ax, 5.6, 5.4, 2.6, 1.5, 'Decoder E3\n2 ConvTranspose\nra F4 (stride 4)', fc='#f4f4f4', ec='#555')
box(ax, 8.8, 6.9, 2.4, 1.3, 'Heatmap 29 kênh\n192×192', fc='#f4f4f4', ec='#555')
box(ax, 11.8, 6.9, 2.4, 1.3, 'Trọng tâm 7×7\ntoạ độ thô p0', fc='#f4f4f4', ec='#555')
box(ax, 5.6, 1.4, 2.6, 1.5, 'Nhánh CNN nông\n2 conv, ra F2\n(stride 2, 64 kênh)', fc='#eef3fb', ec=CA)
box(ax, 8.8, 3.4, 5.4, 2.4, 'Tinh chỉnh lặp (3 tầng)\nr = 6; 3; 1,5 mm\nlấy mẫu biến dạng trên F4, F2\nself-attention giữa 29 điểm\nra bước dịch Δ (mm) và log b', fc='#eef3fb', ec=CA, bold=False)
box(ax, 14.8, 3.6, 2.3, 2.0, 'Toạ độ cuối\np3 (mm)\n+ log b', fc='#eef3fb', ec=CA)
box(ax, 8.6, 0.2, 6.0, 1.8, 'Chỉ khi huấn luyện: nhóm query khử nhiễu\nkhởi tạo = GT + nhiễu\n(Gauss 1–3 mm; 20% dịch chuyển 5–15 mm)', fc='#fdf1e3', ec=CN, fs=8.5)
arr(ax, (2.0, 4.6), (2.6, 4.6)); arr(ax, (5.0, 5.2), (5.6, 6.0)); arr(ax, (8.2, 6.4), (8.8, 7.4))
arr(ax, (11.2, 7.55), (11.8, 7.55)); arr(ax, (13.0, 6.9), (12.4, 5.8)); arr(ax, (8.2, 5.9), (8.8, 5.2))
arr(ax, (1.05, 3.8), (5.6, 2.1)); arr(ax, (8.2, 2.3), (8.8, 3.7)); arr(ax, (14.2, 4.6), (14.8, 4.6))
arr(ax, (11.5, 2.0), (11.5, 3.4), c=CN, ls='--')
ax.text(0.1, 8.7, 'Xám: giữ nguyên E3+.  Xanh: decoder A (nhóm thiết kế).  Cam: nhánh khử nhiễu, chỉ dùng khi huấn luyện.', fontsize=8.5)
ax.text(8.25, 5.95, 'gradient ×0,1', fontsize=7.5, color=CA, rotation=-35)
ax.text(12.75, 6.25, 'dừng gradient', fontsize=7.5, color=CA)
plt.savefig(D + 'h31_arch.png', bbox_inches='tight'); plt.close()

# ---------- Hình 3.2: một tầng tinh chỉnh
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.8), gridspec_kw={'width_ratios': [1, 1.6]})
ax = axs[0]; ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-7, 11); ax.set_ylim(-9, 7)
for r, c, lab in [(6, '#9bb7dd', 'tầng 1: r = 6 mm'), (3, '#4f86c6', 'tầng 2: r = 3 mm'), (1.5, CA, 'tầng 3: r = 1,5 mm')]:
    ax.add_patch(Circle((0, 0), r, fill=False, ec=c, lw=1.2, ls='--'))
    ang = np.linspace(0, 2 * np.pi, 9)[:-1] + 0.3 * r
    ax.scatter(r * 0.8 * np.cos(ang), r * 0.8 * np.sin(ang), s=10, color=c)
    ax.text(7.2, {6:5.5,3:4.3,1.5:3.1}[r], lab, fontsize=8, color=c)
ax.plot(0, 0, 'o', c='k', ms=5); ax.annotate('p(t)', (0, 0), xytext=(-5.5, -7.5), fontsize=9, style='italic', arrowprops=dict(arrowstyle='-', lw=0.6))
ax.plot(1.1, 0.6, '*', c=CG, ms=10); ax.text(1.4, 0.8, 'GT', fontsize=8, color=CG)
ax.set_title('Vùng lấy mẫu thu hẹp dần', fontsize=10)
ax = axs[1]; ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 7.4)
steps = [('Query q (29 × 256)', '#f4f4f4'), ('Dự đoán M = 8 điểm lấy mẫu quanh p(t)\n(tanh · r mm, đổi sang ô lưới)', '#eef3fb'),
         ('Lấy mẫu song tuyến F4 và F2 (nối) → MLP → cộng vào q', '#eef3fb'), ('Self-attention 29 query + FFN', '#eef3fb'),
         ('Đầu ra: Δ = tanh(·)·r (mm), log b\np(t+1) = p(t) + Δ; dừng gradient qua p(t)', '#eef3fb')]
for i, (t, fc) in enumerate(steps):
    y = 6.2 - i * 1.45; box(ax, 0.6, y, 8.8, 1.05, t, fc=fc, fs=8.6)
    if i: arr(ax, (5, y + 1.45), (5, y + 1.05))
plt.tight_layout(); plt.savefig(D + 'h32_stage.png', bbox_inches='tight'); plt.close()

# ---------- Hình 4.1: đường học (valid)
C = O['curves']
def ep(n): return list(range(n))
fig, ax = plt.subplots(figsize=(6.8, 3.6))
b = C['vit_e3_geo100_s1']['val_cent']; r = C['refA_s1']['val_ref']; rc = C['refA_s1']['val_cent']
e = ep(len(b))
ax.plot(e, b, c=CB, lw=1.4, label='Baseline E3+ (trọng tâm)')
ax.plot(e, rc, c=CA, lw=1.0, ls='--', alpha=0.7, label='Decoder A – nhánh thô p0')
ax.plot(e, r, c=CA, lw=1.6, label='Decoder A – sau tinh chỉnh p3')
ax.set_ylim(1.05, 1.6); ax.set_xlim(0, 100); ax.set_xlabel('Epoch'); ax.set_ylabel('MRE tập valid (mm)')
ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig(D + 'h41_curves.png', bbox_inches='tight'); plt.close()

# ---------- Hình 4.2: SDR theo ngưỡng (test)
th = np.arange(0.25, 6.01, 0.25)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(th, T['base']['cdf'], c=CB, lw=1.5, label='Baseline E3+ (TB 3 seed)')
ax.plot(th, T['refA']['cdf'], c=CA, lw=1.8, label='Decoder A (TB 3 seed)')
ax.scatter([2, 2.5, 3, 4], [82.1, 87.9, 92.0, 95.7], marker='s', c='#2e8b57', zorder=5, label='CephViT (số công bố)')
ax.set_xlabel('Ngưỡng t (mm)'); ax.set_ylabel('SDR@t (%)'); ax.set_xlim(0, 6); ax.set_ylim(0, 100)
ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9, loc='lower right')
plt.tight_layout(); plt.savefig(D + 'h42_sdr.png', bbox_inches='tight'); plt.close()

# ---------- Hình 4.3: MRE từng ảnh
b = np.array(T['base']['per_img_mre']); r = np.array(T['refA']['per_img_mre'])
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
ax = axs[0]; ax.scatter(b, r, s=12, c=np.where(r < b, CA, CG), alpha=0.75)
m = max(b.max(), r.max()) + 0.1; ax.plot([0, m], [0, m], 'k--', lw=0.8)
ax.set_xlabel('MRE baseline E3+ (mm)'); ax.set_ylabel('MRE decoder A (mm)'); ax.set_xlim(0, m); ax.set_ylim(0, m)
ax.text(0.05 * m, 0.9 * m, f'{(r < b).sum()}/150 ảnh tốt hơn (xanh)', fontsize=9)
ax = axs[1]; d = r - b
ax.hist(d, bins=np.arange(-0.35, 0.3, 0.025), color=CA, alpha=0.85, edgecolor='white')
ax.axvline(0, c='k', lw=0.8); ax.axvline(d.mean(), c=CG, lw=1.2, ls='--')
ax.text(d.mean() - 0.01, ax.get_ylim()[1] * 0.9, f'TB {d.mean():+.3f} mm', ha='right', fontsize=9, color=CG)
ax.set_xlabel('Hiệu MRE theo ảnh: A − baseline (mm)'); ax.set_ylabel('Số ảnh')
plt.tight_layout(); plt.savefig(D + 'h43_per_image.png', bbox_inches='tight'); plt.close()

# ---------- Hình 4.4: MRE từng điểm mốc
b = np.array(T['base']['per_lm_mre']); r = np.array(T['refA']['per_lm_mre'])
o = np.argsort(-b); y = np.arange(29)
fig, ax = plt.subplots(figsize=(6.6, 7.2))
ax.barh(y + 0.2, b[o], 0.4, color=CB, label='Baseline E3+')
ax.barh(y - 0.2, r[o], 0.4, color=CA, label='Decoder A')
ax.set_yticks(y); ax.set_yticklabels([SYM[i] for i in o], fontsize=9); ax.invert_yaxis()
ax.set_xlabel('MRE tập test (mm), TB 3 seed'); ax.grid(axis='x', alpha=0.25); ax.legend(frameon=False, loc='lower right')
plt.tight_layout(); plt.savefig(D + 'h44_per_landmark.png', bbox_inches='tight'); plt.close()

# ---------- Hình 4.5: theo máy chụp
devs = list(T['base']['dev'].keys())
lab = [f"{d_}\n(n={T['base']['dev'][d_][2]})" for d_ in devs]
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
x = np.arange(len(devs))
for j, (ax, ttl) in enumerate(zip(axs, ['MRE (mm)', 'Số điểm sai > 5 mm'])):
    ax.bar(x - 0.2, [T['base']['dev'][d_][j] for d_ in devs], 0.4, color=CB, label='Baseline E3+')
    ax.bar(x + 0.2, [T['refA']['dev'][d_][j] for d_ in devs], 0.4, color=CA, label='Decoder A')
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7, rotation=30, ha='right'); ax.set_ylabel(ttl); ax.grid(axis='y', alpha=0.25)
axs[0].legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig(D + 'h45_device.png', bbox_inches='tight'); plt.close()

# ---------- Hình 4.6: ablation
names = ['Baseline E3+', 'A bỏ khử nhiễu', 'A không theo mm\n(hệ số sai)', 'Decoder A\nđầy đủ']
mt = [1.204, 1.175, 1.147, 1.145]; mv = [1.176, 1.135, 1.107, 1.115]
fig, ax = plt.subplots(figsize=(6.8, 3.4)); x = np.arange(4)
ax.bar(x - 0.2, mt, 0.4, color=[CB, CN, CN, CA], label='test')
ax.bar(x + 0.2, mv, 0.4, color=[CB, CN, CN, CA], alpha=0.5, hatch='//', edgecolor='white', label='valid')
for i in range(4):
    ax.text(i - 0.2, mt[i] + 0.004, f'{mt[i]:.3f}'.replace('.', ','), ha='center', fontsize=8.5)
    ax.text(i + 0.2, mv[i] + 0.004, f'{mv[i]:.3f}'.replace('.', ','), ha='center', fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9); ax.set_ylim(1.05, 1.23); ax.set_ylabel('MRE (mm), seed 1')
ax.legend(frameon=False, fontsize=9); ax.grid(axis='y', alpha=0.25)
plt.tight_layout(); plt.savefig(D + 'h46_ablation.png', bbox_inches='tight'); plt.close()

# ---------- Hình 4.7: lợi ích tinh chỉnh theo sai số ban đầu
g = T['refine']['gain_by_bin']
labs = ['0–1', '1–2', '2–3', '3–5', '5–10', '>10']
fig, ax = plt.subplots(figsize=(6.6, 3.3))
ax.bar(range(6), [x[3] for x in g], color=CA)
for i, x_ in enumerate(g): ax.text(i, x_[3] + 0.004, f'n={x_[2]}', ha='center', fontsize=8)
ax.set_xticks(range(6)); ax.set_xticklabels(labs); ax.set_xlabel('Sai số của toạ độ thô p0 (mm)')
ax.set_ylabel('Mức giảm sai số TB (mm)'); ax.grid(axis='y', alpha=0.25)
plt.tight_layout(); plt.savefig(D + 'h47_refine_gain.png', bbox_inches='tight'); plt.close()

# ---------- Hình 4.8: ví dụ định tính (vùng răng – môi)
bb = np.array(ex['base']) * [sx, sy]; ra = np.array(ex['refA']) * [sx, sy]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.4))
for ax, (x0, x1, y0, y1, t) in zip(axs, [(1020, 1330, 1060, 840, 'Vùng răng cửa – môi'), (680, 1000, 920, 690, 'Vùng Porion – lồi cầu – PNS')]):
    ax.imshow(im, cmap='gray'); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.axis('off'); ax.set_title(t, fontsize=10)
    ax.scatter(gt[:, 0], gt[:, 1], s=34, facecolors='none', edgecolors=CG, linewidths=1.4, label='GT')
    ax.scatter(bb[:, 0], bb[:, 1], s=22, marker='x', c='#f1c40f', linewidths=1.3, label='Baseline E3+')
    ax.scatter(ra[:, 0], ra[:, 1], s=22, marker='+', c='#3fa9f5', linewidths=1.5, label='Decoder A')
    skip = {'LMT', 'LPM', 'UMT'}
    for (x, y), s in zip(gt, SYM):
        if x0 + 5 < x < x1 - 5 and y1 + 5 < y < y0 - 5 and s not in skip:
            ax.annotate(s, (x, y), xytext=(6, -10 if s in ('UPM', 'LIT') else 5), textcoords='offset points', color='white', fontsize=7)
    L = 5 / ex['pixel_size'] * sx
    ax.plot([x1 - 15 - L, x1 - 15], [y0 - 12, y0 - 12], c='white', lw=2.5); ax.text(x1 - 15 - L / 2, y0 - 18, '5 mm', color='white', fontsize=8, ha='center')
axs[0].legend(loc='lower left', fontsize=8, framealpha=0.6)
plt.tight_layout(); plt.savefig(D + 'h48_example.png', bbox_inches='tight'); plt.close()
print('ok', sorted(os.listdir(D)))
