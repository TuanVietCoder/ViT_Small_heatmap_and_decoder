# [PHÂN TÍCH] Kiểm định bổ sung: Holm theo seed, bootstrap phân cấp (seed x ảnh) cho MRE và SDR@2, ablation decoder A.
# Bảng 4.5 và 4.11. Chạy từ thư mục gốc dự án; cần data/meta.csv, data/landmarks.csv, results/predictions_*.csv.
# SDR@2 của "TB 3 seed" có hai cách gộp, báo cáo nêu cả hai ở mục 4.6:
#   sdr_theo_seed: đếm điểm đạt 2 mm trên từng ảnh của từng seed rồi mới lấy trung bình 3 seed (số chính, Bảng 4.5);
#   mean['dSDR'] : lấy trung bình sai số từng điểm qua 3 seed rồi mới áp ngưỡng 2 mm (số đối chiếu).
# Wilcoxon cho SDR@2 chạy trên SỐ ĐIỂM nguyên của từng ảnh, không chạy trên tỉ lệ %: tỉ lệ là số thực nên các hiệu
# bằng nhau có thể lệch ở chữ số cuối, làm sai việc xếp hạng đồng hạng và làm lệch giá trị p.
import json, numpy as np, pandas as pd
from scipy import stats
D = 'data/'
meta = pd.read_csv(D + 'meta.csv').set_index('id'); gt = pd.read_csv(D + 'landmarks.csv')
SYM = ['A','ANS','B','Me','N','Or','Pog','PNS','Pn','R','S','Ar','Co','Gn','Go','Po','LPM','LIT','LMT','UPM','UIA','UIT','UMT','LIA','Li','Ls','N`','Pog`','Sn']
XY = [f'{s}_{a}' for s in SYM for a in 'xy']
def err(name, split):
    g = gt[gt.split == split].set_index('id'); ids = list(g.index)
    p = pd.read_csv(f'results/predictions_{name}_{split}.csv').set_index('id').loc[ids]
    return np.linalg.norm(p[XY].to_numpy().reshape(-1, 29, 2) - g[XY].to_numpy().reshape(-1, 29, 2), axis=-1) * meta.loc[ids, 'pixel_size'].to_numpy()[:, None]
# Bootstrap là lấy mẫu ngẫu nhiên nên cận CI có thể lệch khoảng 0,001 mm (MRE) hoặc 0,01-0,02 điểm % (SDR@2) khi đổi seed
# hoặc đổi thứ tự các phép so sánh; ví dụ cận dưới CI phân cấp của SDR@2 in ra 0,22 trong khi báo cáo ghi 0,21.
rng = np.random.default_rng(0)
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()
def cmp(ea, eb):
    ma, mb = ea.mean(1), eb.mean(1); d = ma - mb
    ca, cb = (ea <= 2).sum(1), (eb <= 2).sum(1); ds = (ca - cb) / ea.shape[1] * 100   # ca, cb: số điểm đạt 2 mm mỗi ảnh
    idx = rng.integers(0, len(d), (10000, len(d)))
    return dict(dMRE=d.mean(), ci=np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist(), p=stats.wilcoxon(ma, mb).pvalue, better=int((d < 0).sum()),
                dSDR=ds.mean(), ciSDR=np.percentile(ds[idx].mean(1), [2.5, 97.5]).tolist(), pSDR=stats.wilcoxon(ca, cb).pvalue if np.any(ds) else 1.0,
                outA=int((ea > 5).sum()), outB=int((eb > 5).sum()))
def sdr_theo_seed(A, B, nb=20000):
    """Hiệu SDR@2 theo ảnh của từng seed rồi lấy TB 3 seed: Wilcoxon, CI theo ảnh, CI phân cấp seed x ảnh."""
    ca, cb = np.stack([(e <= 2).sum(1) for e in A]), np.stack([(e <= 2).sum(1) for e in B])   # (seed, ảnh)
    k = A[0].shape[1]; n = ca.shape[1]; d = (ca - cb).mean(0) / k * 100
    ci = np.percentile(d[np.random.default_rng(0).integers(0, n, (10000, n))].mean(1), [2.5, 97.5]).tolist()
    bs = []
    for _ in range(nb):
        i = rng.integers(0, n, n)
        bs.append((ca[rng.integers(0, len(A), len(A))][:, i].mean() - cb[rng.integers(0, len(B), len(B))][:, i].mean()) / k * 100)
    return dict(dSDR=d.mean(), ciSDR=ci, pSDR=stats.wilcoxon(ca.sum(0) - cb.sum(0)).pvalue, hier_ciSDR=np.percentile(bs, [2.5, 97.5]).tolist())
R = {}
for sp in ['test', 'valid']:
    B = [err(f'vit_e3_geo100_s{s}_cent', sp) for s in (1, 2, 3)]
    A = [err(f'refA_s{s}_ref', sp) for s in (1, 2, 3)]
    P0 = [err(f'refA_s{s}_cent', sp) for s in (1, 2, 3)]
    ND = err('refA_nodn_s1_ref', sp); NM = err('refA_nomm105_s1_ref', sp)
    r = {'MRE_base': [e.mean() for e in B], 'MRE_A': [e.mean() for e in A], 'MRE_p0': [e.mean() for e in P0],
         'SDpt_base': np.mean([e.std() for e in B]), 'SDpt_A': np.mean([e.std() for e in A])}
    r['seed'] = [cmp(a, b) for a, b in zip(A, B)]
    r['seed_holm_p'] = holm(np.array([x['p'] for x in r['seed']]))
    r['seed_holm_pSDR'] = holm(np.array([x['pSDR'] for x in r['seed']]))
    r['mean'] = cmp(np.mean(A, 0), np.mean(B, 0))
    # bootstrap phân tầng: seed (lấy lại 3 seed mỗi mô hình) x ảnh
    a_img = np.stack([e.mean(1) for e in A]); b_img = np.stack([e.mean(1) for e in B])
    bs = []
    for _ in range(20000):
        ii = rng.integers(0, 150, 150); sa_ = rng.integers(0, 3, 3); sb_ = rng.integers(0, 3, 3)
        bs.append(a_img[sa_][:, ii].mean() - b_img[sb_][:, ii].mean())
    r['hier_ci'] = np.percentile(bs, [2.5, 97.5]).tolist(); r['hier_p_le0'] = float(np.mean(np.array(bs) >= 0))
    r['welch_seed'] = stats.ttest_ind(r['MRE_A'], r['MRE_base'], equal_var=False).pvalue
    r['p0_vs_base'] = cmp(np.mean(P0, 0), np.mean(B, 0))
    r['p0_vs_base_seed'] = [cmp(a, b) for a, b in zip(P0, B)]
    r['A_vs_p0'] = cmp(np.mean(A, 0), np.mean(P0, 0))
    r['sdr_theo_seed'] = sdr_theo_seed(A, B)
    abl = {'nodn_vs_A': cmp(ND, A[0]), 'nodn_vs_base': cmp(ND, B[0]), 'nomm_vs_A': cmp(NM, A[0]), 'nomm_vs_base': cmp(NM, B[0])}
    hp = holm(np.array([v['p'] for v in abl.values()]))
    for (k, v), h in zip(abl.items(), hp): v['p_holm'] = h
    r['abl'] = abl
    R[sp] = r
json.dump(R, open('results/stats2.json', 'w'), indent=1, default=float)
def f(x): return f'{x:.4f}' if isinstance(x, float) else x
for sp in R:
    r = R[sp]; print('==', sp, 'MRE base', np.round(r['MRE_base'], 3), 'A', np.round(r['MRE_A'], 3), 'p0', np.round(r['MRE_p0'], 3), 'SDpt', round(r['SDpt_base'], 3), round(r['SDpt_A'], 3))
    for i, x in enumerate(r['seed']): print(' seed', i + 1, 'dMRE %.3f ci %s p %.2g holm %.2g | dSDR %.2f ci %s p %.2g holm %.2g' % (x['dMRE'], np.round(x['ci'], 3), x['p'], r['seed_holm_p'][i], x['dSDR'], np.round(x['ciSDR'], 2), x['pSDR'], r['seed_holm_pSDR'][i]))
    x = r['mean']; print(' mean dMRE %.3f ci %s p %.2g better %d | dSDR %.2f ci %s p %.2g' % (x['dMRE'], np.round(x['ci'], 3), x['p'], x['better'], x['dSDR'], np.round(x['ciSDR'], 2), x['pSDR']))
    x = r['sdr_theo_seed']; print(' SDR@2 theo seed roi TB: dSDR %.2f ci %s p %.2g hier ci %s' % (x['dSDR'], np.round(x['ciSDR'], 2), x['pSDR'], np.round(x['hier_ciSDR'], 2)))
    print(' hier ci', np.round(r['hier_ci'], 3), 'P(>=0)', r['hier_p_le0'], 'welch seed p', round(r['welch_seed'], 4))
    x = r['p0_vs_base']; print(' p0-base dMRE %.3f ci %s p %.2g out %d vs %d | dSDR %.2f p %.2g' % (x['dMRE'], np.round(x['ci'], 3), x['p'], x['outA'], x['outB'], x['dSDR'], x['pSDR']))
    print(' p0-base per seed', [round(y['dMRE'], 3) for y in r['p0_vs_base_seed']], [(y['outA'], y['outB']) for y in r['p0_vs_base_seed']])
    x = r['A_vs_p0']; print(' A-p0 dMRE %.3f ci %s p %.2g' % (x['dMRE'], np.round(x['ci'], 3), x['p']))
    for k, x in r['abl'].items(): print(' ', k, 'dMRE %.3f ci %s p %.2g holm %.2g | dSDR %.2f ci %s p %.2g' % (x['dMRE'], np.round(x['ci'], 3), x['p'], x['p_holm'], x['dSDR'], np.round(x['ciSDR'], 2), x['pSDR']))
