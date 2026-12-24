"""複数モデルの点数を足し合わせる。混ぜる割合は検証用キットだけで選ぶ"""
import json,itertools,numpy as np,analyze as A
te=A.te; va=np.where(A.qg=='val')[0]; C={}
def sims(n):
    if n not in C:
        g,q=A.emb(n); f=lambda s:(s-s.mean(1,keepdims=True))/s.std(1,keepdims=True); C[n]=(f(q[va]@g.T),f(q[te]@g.T))
    return C[n]
out={}
def run(names,label):
    best=None; W=[w for w in itertools.product(np.arange(0,1.01,.1),repeat=len(names)) if abs(sum(w)-1)<1e-6]
    for w in W:
        h=A.ranks(sum(a*sims(n)[0] for a,n in zip(w,names)),va)==0; m=A.macro(h,va)
        if best is None or m>best[0]: best=(m,w)
    s=sum(a*sims(n)[1] for a,n in zip(best[1],names)); rk=A.ranks(s,te); h=rk==0; b=A.H['hi_vit_b16']
    out[label]=dict(names=names,w=[round(float(x),1) for x in best[1]],macro=round(A.macro(h,te),1),ci=A.boot(h.astype(float),te),tiers=[round(float(h[A.qt[te]==t].mean()*100),1) for t in A.T],top5=round(A.macro(rk<5,te),1),d_vs_ftB=A.dboot(h,b,te)); print(label,out[label])
run(['hi_vit_b16','frozen_siglip2_b16'],'微調整ViT-B＋無調整SigLIP2'); run(['hi_vit_b16','ft_siglip2_b16'],'微調整ViT-B＋微調整SigLIP2'); run(['hi_vit_b16','ft_siglip_b16'],'微調整ViT-B＋微調整SigLIP'); run(['frozen_vit_b16','frozen_siglip2_b16','frozen_siglip_b16'],'無調整3モデル')
json.dump(out,open('fuse.json','w'),ensure_ascii=False,indent=1)
