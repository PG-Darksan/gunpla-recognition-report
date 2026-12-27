"""採点。写真全体の特徴（g）と小片の照合（m）のどちらを使うか、断る線は、検証用だけで決める。テストの正解率は、決めた後に1回だけ出す → result.json"""
import json,sys,numpy as np,feats
from scipy.stats import binomtest
M=('vit_l16','vit_b16','siglip2_g16','siglip2_b16','dinov2_b14'); import os; M=tuple(m for m in M if os.path.exists(f'sims/{m}_edge_test_m.npy') and os.path.exists(f'sims/{m}_frozen_test_m.npy')); ALL=f'all{len(M)}'
TI=('T1','T2','T3','T4'); z=feats.z_; L=lambda m,a,s,k:np.load(f'sims/{m}_{a}_{s}_{k}.npy')
J={s:json.load(open(s+'.json'))['Q'] for s in('val','test')}; q={s:np.array([x[1] for x in J[s]]) for s in J}; T={s:np.array([x[2] for x in J[s]]) for s in J}
def total(ms,a,s,k): return sum(z(L(m,a,s,c)) for m in ms for c in k)/len(ms)/len(k)
def raw(ms,a,s,k): return sum(L(m,a,s,c) for m in ms for c in k)/len(ms)/len(k)
def hit(S,s): return S.argmax(1)==q[s]
def macro(h,s): return float(np.mean([h[(q[s]>=0)&(T[s]==t)].mean() for t in TI])*100)
def boot(h,s): g=np.random.default_rng(0); I=[h[(q[s]>=0)&(T[s]==t)].astype(float) for t in TI]; return [round(float(v),1) for v in np.percentile(np.mean([i[g.integers(0,len(i),(4000,len(i)))].mean(1) for i in I],0)*100,[2.5,97.5])]
def auc(v,s): a,b=v[q[s]>=0][:,None],v[q[s]<0]; return float((a>b).mean()+.5*(a==b).mean())
out={}
for a in('frozen','plain','edge'):
    for n,ms in[(m,(m,)) for m in M]+[(ALL,M)]:
        k=max(('g','m','gm'),key=lambda k:macro(hit(total(ms,a,'val',k),'val'),'val')); S=total(ms,a,'test',k); h=hit(S,'test'); kn=q['test']>=0; r=(-S).argsort(1); vr,tr=raw(ms,a,'val',k),raw(ms,a,'test',k); best=max(np.unique(vr.max(1)),key=lambda t:((vr.max(1)[q['val']>=0]>=t).mean()+(vr.max(1)[q['val']<0]<t).mean()))
        out[f'{n}|{a}']=dict(method=k,val=round(macro(hit(total(ms,a,'val',k),'val'),'val'),1),test=round(macro(h,'test'),1),ci=boot(h,'test'),tiers=[round(float(h[kn&(T['test']==t)].mean()*100),1) for t in TI],top3=round(float(np.mean([q['test'][i] in r[i][:3] for i in np.where(kn)[0]])*100),1),auc=round(auc(tr.max(1),'test'),3),refused=int((tr.max(1)[~kn]<best).sum()),false_refuse=int((tr.max(1)[kn]<best).sum()),hits=h[kn].astype(int).tolist())
if len(sys.argv)>1:
    import opus_quiz; R=opus_quiz.read(sys.argv[1],sys.argv[2]); kn=q['test']>=0; h=np.array([r['top3'][0] for r in R])==q['test']; c=np.array([r['confidence'] for r in R]); out['opus|plain']=dict(test=round(macro(h,'test'),1),ci=boot(h,'test'),tiers=[round(float(h[kn&(T['test']==t)].mean()*100),1) for t in TI],top3=round(float(np.mean([q['test'][i] in R[i]['top3'] for i in np.where(kn)[0]])*100),1),auc=round(auc(c,'test'),3),refused=sum(not R[i]['in_catalog'] for i in np.where(~kn)[0]),false_refuse=sum(not R[i]['in_catalog'] for i in np.where(kn)[0]),hits=h[kn].astype(int).tolist())
def mc(x,y): x,y=map(np.array,(out[x]['hits'],out[y]['hits'])); b,c=int(((x==1)&(y==0)).sum()),int(((x==0)&(y==1)).sum()); return dict(only_a=b,only_b=c,p=round(float(binomtest(b,b+c).pvalue),4) if b+c else 1.)
P={f'{x} vs {y}':mc(x,y) for x,y in[(f'{n}|plain',f'{n}|{o}') for n in M+(ALL,) for o in('edge','frozen')]+[(f'opus|plain',f'{ALL}|{a}') for a in('plain','edge') if 'opus|plain' in out]}
json.dump(dict(rows=out,pairs=P),open('result.json','w'),ensure_ascii=False,indent=1)
for k,v in out.items(): print(k,{a:b for a,b in v.items() if a!='hits'})
for k,v in P.items(): print(k,v)
