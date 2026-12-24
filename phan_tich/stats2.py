# [PHÂN TÍCH] Kiểm định bổ sung: Holm theo seed, bootstrap hai tầng (seed x ảnh), ablation decoder A.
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
rng = np.random.default_rng(0)
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()
def cmp(ea, eb):
    ma, mb = ea.mean(1), eb.mean(1); d = ma - mb
    sa, sb = (ea <= 2).mean(1) * 100, (eb <= 2).mean(1) * 100; ds = sa - sb
    idx = rng.integers(0, len(d), (10000, len(d)))
    return dict(dMRE=d.mean(), ci=np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist(), p=stats.wilcoxon(ma, mb).pvalue, better=int((d < 0).sum()),
                dSDR=ds.mean(), ciSDR=np.percentile(ds[idx].mean(1), [2.5, 97.5]).tolist(), pSDR=stats.wilcoxon(sa, sb).pvalue if np.any(ds) else 1.0,
                outA=int((ea > 5).sum()), outB=int((eb > 5).sum()))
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
    print(' hier ci', np.round(r['hier_ci'], 3), 'P(>=0)', r['hier_p_le0'], 'welch seed p', round(r['welch_seed'], 4))
    x = r['p0_vs_base']; print(' p0-base dMRE %.3f ci %s p %.2g out %d vs %d | dSDR %.2f p %.2g' % (x['dMRE'], np.round(x['ci'], 3), x['p'], x['outA'], x['outB'], x['dSDR'], x['pSDR']))
    print(' p0-base per seed', [round(y['dMRE'], 3) for y in r['p0_vs_base_seed']], [(y['outA'], y['outB']) for y in r['p0_vs_base_seed']])
    x = r['A_vs_p0']; print(' A-p0 dMRE %.3f ci %s p %.2g' % (x['dMRE'], np.round(x['ci'], 3), x['p']))
    for k, x in r['abl'].items(): print(' ', k, 'dMRE %.3f ci %s p %.2g holm %.2g | dSDR %.2f ci %s p %.2g' % (x['dMRE'], np.round(x['ci'], 3), x['p'], x['p_holm'], x['dSDR'], np.round(x['ciSDR'], 2), x['pSDR']))
