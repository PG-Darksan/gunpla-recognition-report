"""広い参照棚（wide.npz）を作り、質問写真と同じ写真（36px の白黒で相関 0.95 超）を棚から外す。練習問題480問（写り毎に120問）と本番120問を並べる。採点はしない"""
import json,numpy as np,os
from PIL import Image
from multiprocessing import Pool
N=288; W=json.load(open('wide.json'))
def one(f):
    if not os.path.exists('dl_wide/'+f): return None
    try: im=Image.open('dl_wide/'+f).convert('RGB')
    except Exception: return None
    k=N/max(im.size); im=im.resize((max(1,round(im.size[0]*k)),max(1,round(im.size[1]*k))),Image.BICUBIC); a=np.asarray(im); e=np.concatenate([a[:4].reshape(-1,3),a[-4:].reshape(-1,3),a[:,:4].reshape(-1,3),a[:,-4:].reshape(-1,3)]); A=np.empty((N,N,3),np.uint8); A[:]=np.median(e,0).astype(np.uint8); y0=(N-a.shape[0])//2; x0=(N-a.shape[1])//2; A[y0:y0+a.shape[0],x0:x0+a.shape[1]]=a; return A
sig=lambda A:(lambda v:(v-v.mean(1,keepdims=True))/(v.std(1,keepdims=True)+1e-6)/np.sqrt(v.shape[1]))(np.stack([np.asarray(Image.fromarray(a).convert('L').resize((36,36),Image.BOX)).astype(np.float32).flatten() for a in A]))
if __name__=='__main__':
    kits=list(W); J=[(k,x[1]) for k in kits for x in W[k]['imgs']]
    with Pool(4) as p: I=p.map(one,[f for _,f in J],chunksize=32)
    ok=[i for i,a in enumerate(I) if a is not None]; print('読めた写真',len(ok),'/',len(J)); p=np.load('prox.npz'); l=np.load('legacy100.npz'); P=json.load(open('prox.json')); T=np.array([q[2] for q in P['Q']]); r=np.random.default_rng(0); sel=np.sort(np.concatenate([r.permutation(np.where(T==t)[0])[:120] for t in('T1','T2','T3','T4')]))
    G=sig([I[i] for i in ok]); drop=set()
    for n,Q in(('練習',p['Q']),('本番 既知',l['Q'][:100]),('本番 未知',l['Q'][100:])):
        s=sig(Q)@G.T; m=s.max(1); d=np.where((s>.95).any(0))[0]; print(n,'似方の分布',np.percentile(m,[50,75,90,95,99,100]).round(3),'0.95超の棚の写真',len(d),'0.90〜0.95',int(((m>.9)&(m<=.95)).sum())); drop|={ok[j] for j in d}
    by={}; [by.setdefault(J[i][0],[]).append(i) for i in ok if i not in drop]; ks=[k for k in kits if k in by]; C=np.stack([I[i] for k in ks for i in (by[k]+[by[k][-1]]*3)[:3]]); print('棚の製品',len(ks),'外した写真',len(drop),'写真が無くなった製品',len({J[i][0] for i in drop}-set(ks)))
    np.savez('wide.npz',C=C,Q=np.concatenate([p['Q'][sel],l['Q']])); [np.save(f'wide_{x}.npy',np.concatenate([np.load(f'prox_{x}.npy')[sel],np.load(f'legacy100_{x}.npy')])) for x in('box','map')]; json.dump(dict(kits=ks,sel=sel.tolist(),dropped=[J[i] for i in sorted(drop)]),open('wide_idx.json','w'))
