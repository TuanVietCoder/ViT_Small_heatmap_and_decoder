# [PHÂN TÍCH] Kiểm tra thang đo mm của Aariz bằng khoảng cách S–N và tính sai số chuẩn hoá theo % S–N (Bảng 4.8).
# Chạy từ thư mục gốc dự án: cần data/meta.csv, data/landmarks.csv và results/predictions_*_test.csv.
import numpy as np, pandas as pd
from scipy import stats

OK = ['ART Plus', 'ProMax 2D', 'ProMax with ProTouch']   # máy có S–N hợp lý (~71–73 mm)
meta = pd.read_csv('data/meta.csv').set_index('id')
gt = pd.read_csv('data/landmarks.csv').set_index('id')
XY = [c for c in gt.columns if c.endswith(('_x', '_y'))]

d = meta.join(gt[XY])
d['SN_mm'] = np.hypot(d.S_x - d.N_x, d.S_y - d.N_y) * d.pixel_size
d['rong_mm'] = d.orig_w * d.pixel_size
print(d.groupby('machine')[['orig_w', 'orig_h', 'pixel_size', 'rong_mm', 'SN_mm']].median().round(3))
print('S–N ngoài 60–90 mm:', int((~d.SN_mm.between(60, 90)).sum()), '/', len(d))
ref = d[d.machine.isin(OK)].SN_mm.median(); thr = 5 / ref * 100
print(f'S–N chuẩn {ref:.1f} mm; ngưỡng tương đương 5 mm = {thr:.2f}% S–N')

t = d[d.split == 'test']


def err(name):
    """Sai số (150, 29) tính theo % S–N của từng ảnh."""
    p = pd.read_csv(f'results/predictions_{name}_test.csv').set_index('id').loc[t.index, XY].to_numpy()
    e = (p - t[XY].to_numpy()).reshape(len(t), -1, 2)
    return np.linalg.norm(e, axis=-1) * t.pixel_size.to_numpy()[:, None] / t.SN_mm.to_numpy()[:, None] * 100


M = {'E3+': [f'vit_e3_geo100_s{s}_cent' for s in (1, 2, 3)], 'A thô': [f'refA_s{s}_cent' for s in (1, 2, 3)],
     'A': [f'refA_s{s}_ref' for s in (1, 2, 3)], 'CephViT': ['cephvit']}
img, tab = {}, {}
for k, names in M.items():
    e = np.stack([err(n) for n in names])
    img[k] = e.mean((0, 2)); out = (e > thr).sum(2).mean(0)
    g = pd.DataFrame({'m': t.machine.to_numpy(), 'mre': img[k], 'out': out}).groupby('m')
    tab[k + ' %S–N'] = g.mre.mean().round(3); tab[k + ' sai lớn'] = g.out.sum().round(1)
    print(f'{k}: {img[k].mean():.3f}% S–N = {img[k].mean() * ref / 100:.2f} mm quy đổi; điểm sai lớn từng seed',
          (e > thr).sum((1, 2)).tolist())
print(pd.DataFrame(tab).to_string())
rng = np.random.default_rng(0)
for a, b in (('A', 'E3+'), ('A', 'CephViT'), ('E3+', 'CephViT')):
    x = img[a] - img[b]; ci = np.percentile(x[rng.integers(0, len(x), (10000, len(x)))].mean(1), [2.5, 97.5])
    print(f'{a} − {b}: {x.mean():+.3f} CI [{ci[0]:.3f}; {ci[1]:.3f}] tốt hơn {int((x < 0).sum())}/{len(x)} p = {stats.wilcoxon(x).pvalue:.1e}')
