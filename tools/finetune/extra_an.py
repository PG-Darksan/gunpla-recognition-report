"""extra.py の結果を集計する"""
import json,numpy as np,analyze as A
te=A.te; use=np.where(A.qg!='seen')[0]; pos={int(v):i for i,v in enumerate(use)}; ti=np.array([pos[int(i)] for i in te]); o={}
def rec(s): rk=A.ranks(s,te); h=rk==0; return h,dict(macro=round(A.macro(h,te),1),ci=A.boot(h.astype(float),te),tiers=[round(float(h[A.qt[te]==t].mean()*100),1) for t in A.T],top5=round(A.macro(rk<5,te),1),top8=round(A.macro(rk<8,te),1))
for tag,run in (('frozen_siglip2','frozen_siglip2_b16'),('frozen_vit_b16','frozen_vit_b16'),('hi_vit_b16','hi_vit_b16')):
    g,q=A.emb(run); e=np.load(f'extra_seg_{tag}.npy')[ti]; h0,r0=rec(q[te]@g.T); h1,r1=rec(e@g.T); r1['d']=A.dboot(h1,h0,te); o['seg_'+tag]=r1; o['raw_'+tag]=r0
    if tag=='frozen_siglip2': hs=h1
    if tag=='hi_vit_b16': o['ft_vs_seg']=A.dboot(h0,hs,te)
for tag,run in (('frozen_siglip2','frozen_siglip2_b16'),('hi_vit_b16','hi_vit_b16')):
    g,q=A.emb(run); z=np.load(f'extra_mv_{tag}.npz'); s=q[te]@g.T; h0,_=rec(s); s2=s.copy(); a=q[te]@z['e'].astype(np.float32).T
    for j,k in enumerate(z['k']): s2[:,k]=np.maximum(s2[:,k],a[:,j])
    h1,r1=rec(s2); r1['d']=A.dboot(h1,h0,te); r1['added']=int(len(z['k'])); r1['views_test']=round(1+float(np.isin(z['k'],np.unique(A.qk[te])).sum()/150),2); r1['views_all']=round(1+len(z['k'])/582,2); o['mv_'+tag]=r1
json.dump(o,open('extra.json','w'),ensure_ascii=False,indent=1)
for k,v in o.items(): print(k,v)
