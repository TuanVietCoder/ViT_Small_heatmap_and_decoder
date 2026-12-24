# [PHÂN TÍCH] Các số trong báo cáo không nằm ở stats2.py, thang_do.py, analysis_cell.py (mục 1.3.5, 4.5, 4.7, 4.12, 4.13, 5.2, 5.3).
# Chạy từ thư mục gốc dự án; cần data/meta.csv, data/landmarks.csv và results/predictions_*_test.csv.
import numpy as np, pandas as pd
from scipy import stats

meta = pd.read_csv('data/meta.csv').set_index('id'); gt = pd.read_csv('data/landmarks.csv').set_index('id')
XY = [c for c in gt.columns if c.endswith(('_x', '_y'))]; SYM = [c[:-2] for c in XY[::2]]
gt = gt[gt.split == 'test']; ids = gt.index
ps = meta.loc[ids, 'pixel_size'].to_numpy(); G = gt[XY].to_numpy().reshape(len(ids), -1, 2)
N = len(ids); IDX = np.random.default_rng(0).integers(0, N, (10000, N))


def xy(name): return pd.read_csv(f'results/predictions_{name}_test.csv').set_index('id').loc[ids, XY].to_numpy().reshape(N, -1, 2)
def err(p): return np.linalg.norm(p - G, axis=-1) * ps[:, None]
def ci(x): return '[%.3f; %.3f]' % tuple(np.percentile(x[IDX].mean(1), [2.5, 97.5]) + 0.0)
def welch(a, b): return stats.ttest_ind(a, b, equal_var=False).pvalue


S = (1, 2, 3)
pA, p0 = np.stack([xy(f'refA_s{s}_ref') for s in S]), np.stack([xy(f'refA_s{s}_cent') for s in S])
B = np.stack([err(xy(f'vit_e3_geo100_s{s}_cent')) for s in S]); A = np.stack([err(p) for p in pA]); P0 = np.stack([err(p) for p in p0])
C = err(xy('cephvit'))

print('== Mục 4.7: CephViT chạy lại trên 150 ảnh test')
print(f'  CephViT MRE {C.mean():.3f}, SD {C.std():.2f}, SDR@2/2,5/3/4', [round(float(100 * (C <= t).mean()), 2) for t in (2, 2.5, 3, 4)], 'sai > 5 mm:', int((C > 5).sum()))
for n, X in (('decoder A', A), ('E3+', B)):
    d = X.mean((0, 2)) - C.mean(1)
    print(f'  {n} - CephViT: {d.mean():+.3f} mm, thấp hơn {(d < 0).sum()}/{N} ảnh, p = {stats.wilcoxon(d).pvalue:.1e}; từng seed', [int((x.mean(1) < C.mean(1)).sum()) for x in X])
i19 = list(range(16)) + [SYM.index(k) for k in ('UMT', 'UIT', 'LMT')]   # 19 điểm theo CephRes-MHNet
for n, X in (('E3+', B), ('decoder A', A)):
    print(f'  19 điểm, {n}: MRE {X[:, :, i19].mean():.3f}, SDR@2 {100 * (X[:, :, i19] <= 2).mean():.2f}')

print('== Mục 1.3.5 và Bảng 4.3: hai lượt chạy E3 (lượt của đề cương và lượt chạy lại seed 1)')
for n in ('vit', 'vit_dev_s1'):
    e = err(xy(n))
    print(f'  {n}: MRE {e.mean():.3f}, SD {e.std():.2f}, SDR@2/2,5/3/4', [round(float(100 * (e <= t).mean()), 2) for t in (2, 2.5, 3, 4)], f'sai > 5 mm: {(e > 5).sum()}; E3+ thấp hơn {e.mean() - B.mean():.3f} mm')

print('== Mục 4.5 và 4.12: số điểm sai > 5 mm')
nb = lambda X: (X > 5).sum((1, 2))
print(f'  từng seed: E3+ {nb(B)}, toạ độ thô {nb(P0)}, decoder A {nb(A)}; Welch A/E3+ p = {welch(nb(A), nb(B)):.2f}, thô/E3+ p = {welch(nb(P0), nb(B)):.2f}')
big = P0 > 5
print(f'  tầng tinh chỉnh: {big.sum()} điểm sai lớn ở toạ độ thô, sửa {(big & (A <= 5)).sum()}, làm hỏng {(~big & (A > 5)).sum()}, còn {(A > 5).sum()}')

print('== Mục 5.2 và 5.3: bước dịch của ba tầng cộng lại (tối đa 10,5 mm mỗi trục)')
step = np.linalg.norm(pA - p0, axis=-1) * ps[None, :, None]; off = (np.abs(p0 - G[None]) * ps[None, :, None, None]).max(-1)
print(f'  trung vị mọi điểm {np.median(step):.2f} mm; ở điểm sai lớn {np.median(step[big]):.2f} mm; vị trí đúng trong tầm: {(off[big] <= 10.5).sum()}/{big.sum()}')

print('== Mục 4.13: tách phần chênh khi bỏ khử nhiễu (seed 1)')
n0, n1 = err(xy('refA_nodn_s1_cent')), err(xy('refA_nodn_s1_ref'))
a = n0.mean(1) - P0[0].mean(1); b = (n1 - n0).mean(1) - (A[0] - P0[0]).mean(1)
print(f'  ở toạ độ thô {a.mean():+.3f} CI {ci(a)}; ở tầng tinh chỉnh {b.mean():+.3f} CI {ci(b)}')
