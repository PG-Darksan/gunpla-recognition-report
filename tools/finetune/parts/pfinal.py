"""本番の部品問題を解く。重み・標準化・断る線は、全て練習問題（pdev）で決めて固定。 pfinal.py <モデル名,…> [score]
   score を付けた時だけ本番を採点し、回数を real_count.txt に残す"""
import sys,json,time,os
from fit import *
from unk3 import evalu,twins
ms=sys.argv[1].split(','); d=np.load('pdev.npz'); y,kit=d['y'],d['kit']; k=kit[y]; X,N=feats('pdev',ms); mu,sd=X.mean((0,1)),X.std((0,1)); w=train((X-mu)/sd,y)
r,S=evalu(ms); T=twins()|np.eye(len(kit),dtype=bool); near=np.where(T[y],-1e9,S).max(1); far=np.where(kit[None]==k[:,None],-1e9,S).max(1); kn=S.max(1); hit=S.argmax(1)==y; un=np.r_[near,far]
cand=np.unique(np.r_[kn,un]); J=[((kn>=c)&hit).mean()+(un<c).mean() for c in cand]; line=float(cand[int(np.argmax(J))]); print('断る線',round(line,2),'練習：正しく答えた既知 %.1f%%、断れた未知 %.1f%%（近い %.1f 遠い %.1f）'%(((kn>=line)&hit).mean()*100,(un<line).mean()*100,(near<line).mean()*100,(far<line).mean()*100)); print('重み',' '.join(f'{n}:{v:.2f}' for n,v in zip(N,w)))
if len(sys.argv)<3: sys.exit()
open('real_count.txt','a').write(time.strftime('%F %T ')+sys.argv[1]+'\n'); print('本番の採点',len(open('real_count.txt').read().split('\n'))-1,'回目')
z=np.load('preal.npz'); Y,c,t,u=z['y'],z['cand'],z['t'],z['unk']; R=((feats('preal',ms)[0]-mu)/sd)@w; n=np.arange(100); K=Y>=0; out={}
def rep(name,S_):
    top=S_.argmax(1); v=S_.max(1); ok=(top==Y)&K; a=auc(v[K],v[~K]); g=np.random.default_rng(0); B=[ok[:80][g.integers(0,80,80)].mean() for _ in range(4000)]; h=u=='HARD_UNK'
    print(f"{name}: 正解率 {ok[:80].mean()*100:.1f}%（{ok.sum()}/80、95%区間 {np.percentile(B,2.5)*100:.0f}〜{np.percentile(B,97.5)*100:.0f}） "+' '.join(f"{q[-2:]} {ok[:80][t[:80]==q].mean()*100:.0f}({(t[:80]==q).sum()})" for q in('P-T1','P-T2','P-T3'))+f"  AUC {a:.3f}（近い {auc(v[K],v[h]):.3f} 遠い {auc(v[K],v[~K&~h]):.3f}）  線で断る：既知の正答 {(ok&(v>=line)).sum()}/80、未知 {(v[~K]<line).sum()}/20",flush=True); out[name]=dict(ok=ok[:80].astype(int).tolist(),v=v.tolist(),top=top.tolist(),auc=a,line=line)
m=np.full_like(R,-1e9); m[n[:,None],c]=R[n[:,None],c]; rep('生成AIと同じ候補5件',m); rep('80部品全て',R); json.dump(out,open(f"real_{'_'.join(ms)}.json",'w'))
