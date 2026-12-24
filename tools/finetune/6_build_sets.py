"""棚（1キット1枚）と評価問題 T1〜T4 を固定の乱数で作る"""
import json,numpy as np
from collections import defaultdict
from multiprocessing import Pool
import aug
R=json.load(open('rows.json')); X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); info=json.load(open('manifest.json'))['kits']
by=defaultdict(list)
for i,r in enumerate(R): by[r['kit']].append(i)
kits=sorted(k for k in by if any(R[i]['role']=='view' and R[i]['j']==0 for i in by[k])); kid={k:i for i,k in enumerate(kits)}; rng=np.random.default_rng(42)
gal=[next(i for i in by[k] if R[i]['role']=='view' and R[i]['j']==0) for k in kits]
tr=[k for k in kits if info[k]['split']=='train']; seen=set(rng.choice(tr,150,replace=False)); hold=set(); Q=[]
pick=lambda L,n:[int(x) for x in rng.permutation(L)[:n]]
for k in kits:
    s=info[k]['split']; g=lambda r:[i for i in by[k] if R[i]['role']==r and not(r=='view' and R[i]['j']==0)]
    if s=='train' and k not in seen: continue
    if s=='train': v=g('view')[-1:]; p=g('pose')[-1:]; c=g('close')[-1:]; hold.update(v+p+c); grp='seen'
    else: v=pick(g('view'),2); p=pick(g('pose'),2); c=pick(g('close'),2); grp=s
    for i in v+p: Q+=[(i,kid[k],grp,t) for t in('T1','T3','T4')]
    for i in c: Q.append((i,kid[k],grp,'T2'))
def mk(a): j,(i,_,_,t)=a; return aug.tier(np.asarray(X[i]),np.asarray(M[i]),t,np.random.default_rng(1000+j))
if __name__=='__main__':
    with Pool(4) as p: E=np.stack(p.map(mk,list(enumerate(Q)),chunksize=64))
    train=[i for i,r in enumerate(R) if info[r['kit']]['split']=='train' and i not in hold and r['kit'] in kid]
    np.save('E.npy',np.concatenate([np.stack([X[i] for i in gal]),E]))
    json.dump(dict(kits=kits,gal=gal,Q=[(int(a),int(b),c,d) for a,b,c,d in Q],train=train,ksplit=[info[k]['split'] for k in kits]),open('sets.json','w'))
    from collections import Counter; print('kits',len(kits),'train imgs',len(train),'train kits',len({R[i]['kit'] for i in train}),Counter((q[2],q[3]) for q in Q))
    assert not set(train)&{q[0] for q in Q}
