"""以前と同じ「SigLIP＋DINOv2」の組を、再学習前と再学習後で比べる。混ぜる割合は検証用キットだけで選ぶ。FT_WORK の作業フォルダで analyze.py の後に実行する"""
import json,itertools,os,numpy as np,analyze as A
te=A.te; va=np.where(A.qg=='val')[0]; C={}; H={}; out={}
def sims(n):
    if n not in C:
        g,q=A.emb(n); f=lambda s:(s-s.mean(1,keepdims=True))/s.std(1,keepdims=True); C[n]=(f(q[va]@g.T),f(q[te]@g.T))
    return C[n]
def run(label,names):
    best=None
    for w in itertools.product(range(0,11),repeat=len(names)):
        if sum(w)!=10: continue
        m=A.macro(A.ranks(sum(a/10*sims(n)[0] for a,n in zip(w,names)),va)==0,va)
        if best is None or m>best[0]: best=(m,w)
    s=sum(a/10*sims(n)[1] for a,n in zip(best[1],names)); rk=A.ranks(s,te); h=rk==0; H[label]=h
    out[label]=dict(names=names,w=[x/10 for x in best[1]],val=round(best[0],1),macro=round(A.macro(h,te),1),ci=A.boot(h.astype(float),te),tiers=[round(float(h[A.qt[te]==t].mean()*100),1) for t in A.T],top5=round(A.macro(rk<5,te),1),top8=round(A.macro(rk<8,te),1)); print(label,{k:v for k,v in out[label].items() if k!='names'})
D2='hi_dinov2_b14' if os.path.exists('runs/hi_dinov2_b14.json') and A.RUN['hi_dinov2_b14']['val_250']['macro_top1']>A.RUN['ft_dinov2_b14']['val_250']['macro_top1'] else 'ft_dinov2_b14'; print('DINOv2 =',D2)
run('前 SigLIP2＋DINOv2',['frozen_siglip2_b16','frozen_dinov2_b14']); run('後 SigLIP2＋DINOv2',['ft_siglip2_b16',D2]); run('後 SigLIP＋DINOv2',['ft_siglip_b16',D2]); run('後 ViT-B＋DINOv2',['hi_vit_b16',D2]); run('後 ViT-B＋SigLIP2＋DINOv2',['hi_vit_b16','ft_siglip2_b16',D2]); run('後 ViT-B＋SigLIP＋DINOv2',['hi_vit_b16','ft_siglip_b16',D2])
b=A.H['hi_vit_b16']
for k in out: out[k]['d_vs_vitb']=A.dboot(H[k],b,te); out[k]['d_vs_before']=A.dboot(H[k],H['前 SigLIP2＋DINOv2'],te); print(k,'vs ViT-B単体',out[k]['d_vs_vitb'],'vs 前',out[k]['d_vs_before'])
json.dump(out,open('fuse2.json','w'),ensure_ascii=False,indent=1)
