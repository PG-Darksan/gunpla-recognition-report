"""全条件の集計。キット単位の再標本化による95%区間と McNemar 検定"""
import json,glob,os,numpy as np
from math import comb
D=json.load(open('sets.json')); Q=D['Q']; qk=np.array([q[1] for q in Q]); qg=np.array([q[2] for q in Q]); qt=np.array([q[3] for q in Q]); T=('T1','T2','T3','T4'); rng=np.random.default_rng(0)
RUN={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob('runs/*.json')}
def emb(n): z=np.load(f'runs/{n}.npz'); return z['g'].astype(np.float32),z['q'].astype(np.float32)
def ranks(s,sel): own=s[np.arange(len(sel)),qk[sel]]; return (s>own[:,None]).sum(1)
def macro(h,sel): return float(np.mean([h[qt[sel]==t].mean() for t in T])*100)
def boot(h,sel,n=2000):  # キット単位の再標本化による95%区間
    ks=np.unique(qk[sel]); idx={k:np.where(qk[sel]==k)[0] for k in ks}; A=np.zeros((len(ks),4)); N=np.zeros((len(ks),4))
    for a,k in enumerate(ks):
        for b,t in enumerate(T): m=idx[k][qt[sel][idx[k]]==t]; A[a,b]=h[m].sum(); N[a,b]=len(m)
    r=rng.integers(len(ks),size=(n,len(ks))); v=(A[r].sum(1)/N[r].sum(1)).mean(1)*100; return [round(float(x),1) for x in np.percentile(v,[2.5,97.5])]
def dboot(a,b,sel,n=2000):  # 差（a−b）の95%区間。同じキットを同時に再標本化する
    ks=np.unique(qk[sel]); A=np.zeros((len(ks),4)); N=np.zeros((len(ks),4)); d=a.astype(float)-b.astype(float); r0=np.random.default_rng(1)
    for i,k in enumerate(ks):
        for j,t in enumerate(T): m=(qk[sel]==k)&(qt[sel]==t); A[i,j]=d[m].sum(); N[i,j]=m.sum()
    r=r0.integers(len(ks),size=(n,len(ks))); v=(A[r].sum(1)/N[r].sum(1)).mean(1)*100; return [round(float(x),1) for x in np.percentile(v,[2.5,97.5])]
def mcnemar(a,b): x=int((a&~b).sum()); y=int((~a&b).sum()); n=x+y; k=min(x,y); return y,x,(min(1.,2*sum(comb(n,i) for i in range(k+1))/2**n) if n<1000 else 0.)
te=np.where(qg=='test')[0]; S={}; H={}
out={'runs':{}, 'n_test':len(te)}
for n in sorted(RUN):
    g,q=emb(n); s=q[te]@g.T; S[n]=s; rk=ranks(s,te); H[n]=rk==0; r=RUN[n]; b=r['test']; mt=float(np.mean([b[t]['top1'] for t in T])); ok=abs(mt-macro(rk==0,te))<.3  # 保存した特徴は16ビット。学習が崩れたモデルは丸めで同点になるので、点は丸め前の値を使い、区間は出さない
    out['runs'][n]=dict(macro=round(mt,1),ci=boot((rk==0).astype(float),te) if ok else None,top5=round(macro(rk<5,te),1),top8=round(macro(rk<8,te),1),tiers=[round(b[t]['top1'],1) for t in T],auc=round(b['all']['auc'],3),val=round(r['val_250']['macro_top1'],1),t150=round(r['test_150']['macro_top1'],1),seen=[round(r['seen'][t]['top1'],1) for t in T]+[round(r['seen']['macro_top1'],1)] if 'seen' in r else None,alpha=r['alpha'],val_alpha=r.get('val_alpha'),lr=r.get('lr'),train_sec=r['train_sec'],train_images=r['train_images'],train_kits=r['train_kits'],samples=r['samples'],early=r.get('early'))
for n in RUN:
    if n.startswith('ft_') and 'frozen_'+n[3:] in H: y,x,p=mcnemar(H['frozen_'+n[3:]],H[n]); out['runs'][n].update(fix=y,brk=x,p=p,dci=dboot(H[n],H['frozen_'+n[3:]],te))
    if n.startswith('c_') and n!='c_ref' and 'c_ref' in H: y,x,p=mcnemar(H['c_ref'],H[n]); out['runs'][n].update(fix=y,brk=x,p=p,dci=dboot(H[n],H['c_ref'],te))
for n in RUN:
    if n.startswith('s_') and n!='s_ref' and 's_ref' in H: y,x,p=mcnemar(H['s_ref'],H[n]); out['runs'][n].update(fix=y,brk=x,p=p,dci=dboot(H[n],H['s_ref'],te))
json.dump(out,open('analysis.json','w'),ensure_ascii=False,indent=1)
if __name__=='__main__':
    for n,r in sorted(out['runs'].items(),key=lambda x:-x[1]['macro']): print(f"{n:22s} {r['macro']:5.1f} {r['ci']} top5 {r['top5']} {r['tiers']} val {r['val']} t150 {r['t150']} auc {r['auc']} seen {r['seen'][-1] if r['seen'] else '-'} a{r['alpha']} {r['train_sec']}s fix/brk {r.get('fix')}/{r.get('brk')} dCI={r.get('dci')}")
