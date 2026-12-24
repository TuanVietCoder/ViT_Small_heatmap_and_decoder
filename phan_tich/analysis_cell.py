# [PHÂN TÍCH] Tạo results/report_analysis.json cho figs.py. Gộp 3 seed của E3+ và decoder A; phân tích theo điểm mốc, máy chụp, góc SNA/SNB/ANB.
import json, glob, os, re, numpy as np, pandas as pd
# Thư mục dự án (có data/ và results/): mặc định là thư mục đang đứng; trên Colab đặt CEPH_ROOT=/content/drive/MyDrive/ThS/ComputerVision
R=os.environ.get('CEPH_ROOT','.')
meta=pd.read_csv(R+'/data/meta.csv').set_index('id')
gtall=pd.read_csv(R+'/data/landmarks.csv')
SYM=['A','ANS','B','Me','N','Or','Pog','PNS','Pn','R','S','Ar','Co','Gn','Go','Po','LPM','LIT','LMT','UPM','UIA','UIT','UMT','LIA','Li','Ls','N`','Pog`','Sn']
XY=[f'{s}_{a}' for s in SYM for a in 'xy']
def P(name,split):
    return pd.read_csv(f'{R}/results/predictions_{name}_{split}.csv').set_index('id')
def err(name,split):
    g=gtall[gtall.split==split].set_index('id'); ids=list(g.index)
    p=P(name,split).loc[ids]
    e=np.linalg.norm(p[XY].to_numpy().reshape(-1,29,2)-g[XY].to_numpy().reshape(-1,29,2),axis=-1)*meta.loc[ids,'pixel_size'].to_numpy()[:,None]
    return e, ids, p[XY].to_numpy().reshape(-1,29,2), g[XY].to_numpy().reshape(-1,29,2)
def ang(k):
    S,N,A,B=[k[:,SYM.index(x)] for x in 'S N A B'.split()]
    def a(p,q,r):
        u=p-q; v=r-q
        return np.degrees(np.arccos(np.clip((u*v).sum(-1)/np.linalg.norm(u,axis=-1)/np.linalg.norm(v,axis=-1),-1,1)))
    sna=a(S,N,A); snb=a(S,N,B); return sna,snb,sna-snb
out={}
for split in ['test','valid']:
    E={}
    for tag,nm in [('base','vit_e3_geo100_s{}_cent'),('refA','refA_s{}_ref'),('refAcent','refA_s{}_cent')]:
        E[tag]=[err(nm.format(s),split) for s in (1,2,3)]
    for tag,nm in [('nodn','refA_nodn_s1_ref'),('nomm','refA_nomm105_s1_ref')]:
        E[tag]=[err(nm,split)]
    ids=E['base'][0][1]; dev=meta.loc[ids,'machine'].to_numpy()
    o={}
    for t,L in E.items():
        em=np.stack([x[0] for x in L])          # seeds,150,29
        d={'per_lm_mre':np.round(em.mean((0,1)),3).tolist(),
           'per_lm_out':np.round((em>5).sum((1)).mean(0),2).tolist(),
           'per_img_mre':np.round(em.mean(2).mean(0),6).tolist(),
           'cdf':[round(float(100*(em<=t).mean()),2) for t in np.arange(0.25,6.01,0.25)],
           'dev':{dv:[round(float(em[:,dev==dv].mean()),3), round(float((em[:,dev==dv]>5).sum((1,2)).mean()),1), int((dev==dv).sum())] for dv in sorted(set(dev))},
           'hist_out':np.histogram(em[em>5],bins=[5,7.5,10,15,20,100])[0].tolist()}
        # goc lam sang
        ae=[]
        for (e_,i_,p_,g_) in L:
            pa=ang(p_); ga=ang(g_); ae.append([float(np.mean(np.abs(x-y))) for x,y in zip(pa,ga)])
        d['angle_mae']=np.round(np.mean(ae,0),3).tolist()
        o[t]=d
    # tinh chinh: cent -> ref cua refA, gop 3 seed
    ec=np.stack([x[0] for x in E['refAcent']]); er=np.stack([x[0] for x in E['refA']])
    o['refine']={'improved_pct':round(float(100*(er<ec).mean()),2),'worse_pct':round(float(100*(er>ec).mean()),2),
                 'out_cent':int((ec>5).sum()),'out_ref':int((er>5).sum()),'fixed':int(((ec>5)&(er<=5)).sum()),'broken':int(((ec<=5)&(er>5)).sum()),
                 'gain_by_bin':[[lo,hi,int(((ec>lo)&(ec<=hi)).sum()),round(float((ec-er)[(ec>lo)&(ec<=hi)].mean()),3)] for lo,hi in [(0,1),(1,2),(2,3),(3,5),(5,10),(10,100)]]}
    o['ids']=ids
    if split=='test':
        b=np.stack([x[0] for x in E['base']]).mean((0,2)); r=np.stack([x[0] for x in E['refA']]).mean((0,2))
        dd=b-r; j=int(np.argsort(dd)[int(len(dd)*0.75)])
        o['example']={'id':ids[j],'machine':dev[j],'mre_base':round(float(E['base'][0][0][j].mean()),3),'mre_refA':round(float(E['refA'][0][0][j].mean()),3),
                      'gt':np.round(E['base'][0][3][j],1).tolist(),'base':np.round(E['base'][0][2][j],1).tolist(),'refA':np.round(E['refA'][0][2][j],1).tolist(),
                      'pixel_size':float(meta.loc[ids[j],'pixel_size'])}
    out[split]=o
# duong hoc
cs={}
for n in ['vit_e3_geo100_s1','refA_s1','refA_nodn_s1','refA_nomm105_s1']:
    try:
        c=pd.read_csv(f'{R}/results/checkpoint_selection_{n}.csv'); cs[n]={k:np.round(c[k].to_numpy(),3).tolist() for k in c.columns if k.startswith('val_') or k.startswith('loss')}
    except Exception as ex: cs[n]=str(ex)
out['curves']=cs
# thoi gian moi epoch tu log
tm={}
for f in glob.glob(R+'/results/*.log'):
    t=[int(x) for x in re.findall(r'\((\d+)s\)', open(f).read())]
    if t: tm[f.split('/')[-1]]=[len(t), round(float(np.median(t)),1)]
out['epoch_time']=tm
s=json.dumps(out,ensure_ascii=False,separators=(',',':'))
open(R+'/results/report_analysis.json','w').write(s)
print(len(s)); print('DONE')
