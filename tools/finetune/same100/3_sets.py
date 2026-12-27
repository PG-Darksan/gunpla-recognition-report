"""本番と同じ100製品の別の写真を、学習用・早期停止の検証用・練習問題に分ける（本番の写真は全部外す）
   出力：sets.json・E.npy（train.py 用）、prox.npz・prox.json（練習問題。棚は本番と同じ300枚）、legacy_ex2.json（空）"""
import json,os,sys,numpy as np
from collections import defaultdict,Counter
from multiprocessing import Pool
sys.path[:0]=[os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import aug
R=json.load(open('rows.json')); X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); z=np.load('sim.npz'); m=json.load(open('legacy/meta.json')); K=[f'K{i:03d}' for i in range(1,101)]
P=z['px']@z['pb'].T; cat=P[:,:300].max(1)>.95; kit=np.array([r['kit'] for r in R]); role=np.array([r['role'] for r in R]); test=(P[:,300:].max(1)>.95)|np.array([r['src'] for r in R])  # test：本番の写真（未知20枚も）と、その元の写真
src=defaultdict(list)  # 元が見付からない1枚（K020）は、集めた写真の中に無い
for j in np.where(test)[0]: src[kit[j]].append(j)
near=np.array([bool(src[kit[j]]) and float((z['dx'][j]@z['dx'][src[kit[j]]].T).max())>.95 for j in range(len(R))])&~cat&~test  # 本番の写真とほぼ同じ見え方の物も外す
own=np.array([float((z['dx'][j]@z['db'][[K.index(kit[j])+100*v for v in(0,1,2)]].T).max()) for j in range(len(R))]); part=np.isin(role,['other','exc'])&(own<.6)  # 武器や部品だけの写真
GROUP={'K056__h22_13.jpg'}  # 他の製品が一緒に写る写真（目で見て確認）
ok=~test&~near&~part&np.array([r['file'] not in GROUP for r in R]); rng=np.random.default_rng(7); V=[];T=[];hold=set(); cnt={}
for a,k in enumerate(K):
    f=lambda *ro:[j for j in np.where((kit==k)&ok&~cat)[0] if role[j] in ro]; po,cl=f('pose'),f('close'); free=len(f('view','pose','close','other','exc')); po=[int(x) for x in rng.permutation(po)]; cl=[int(x) for x in rng.permutation(cl)]
    if len(po)<3: po+=[int(x) for x in rng.permutation(f('view'))]
    nt,nv=(2,1) if free>=12 else (1,0) if free>=4 else (0,0); t,v,c,w=po[:nt],po[nt:nt+nv],cl[:nt],cl[nt:nt+nv]; hold.update(t+v+c+w); T+=[(i,a,'T1') for i in t]+[(i,a,'T2') for i in c]+[(i,a,s) for i in t for s in('T3','T4')]; V+=[(i,a,'T1') for i in v]+[(i,a,'T2') for i in w]+[(i,a,s) for i in v for s in('T3','T4')]
    cnt[k]=(int(((kit==k)&ok).sum())-len({*t,*v,*c,*w}),len(t+c),len(v+w),free)
train=[int(j) for j in np.where(ok)[0] if j not in hold]
def mk(z):
    n,(i,a,t)=z; r=np.random.default_rng(n); x,y=np.asarray(X[i]),np.asarray(M[i])
    if t in('T1','T2'): return x
    if t=='T3': return np.asarray(aug.room(x,y,r,'val',.4,.8,10,(.75,1.15),(.8,1.),.0))
    return np.asarray(aug.room(x,y,r,'val',.28,.6,20,(.35,.85),(.5,.9),.35))
if __name__=='__main__':
    with Pool(4) as p: et=np.stack(p.map(mk,[(5000+n,q) for n,q in enumerate(T)],chunksize=32)); ev=np.stack(p.map(mk,[(9000+n,q) for n,q in enumerate(V)],chunksize=32))
    sys.argv=['x','legacy/images']; import legacy as L; C=np.stack([L.load(f'legacy/images/catalog_v{v}/{k}.webp') for k in K for v in(1,2,3)]); nm={k['id']:k['name'] for k in m['kits']}
    np.savez('prox.npz',C=C,Q=et); json.dump(dict(kits=K,names=[nm[k] for k in K],Q=T),open('prox.json','w'),ensure_ascii=False); np.save('E.npy',np.concatenate([C[::3],ev,et]))
    json.dump(dict(kits=K,gal=[-1]*100,Q=[(i,a,'val',t) for i,a,t in V]+[(i,a,'test',t) for i,a,t in T],train=train,ksplit=['val']*100),open('sets.json','w')); json.dump([],open('legacy_ex2.json','w')); json.dump(cnt,open('counts.json','w'))
    use=set(train)|hold; assert not use&set(np.where(test)[0]) and not set(train)&hold and {kit[j] for j in train}==set(K); assert P[sorted(use)][:,300:].max()<.95
    print('学習',len(train),'枚',len({kit[j] for j in train}),'製品／外した物：本番の元',int(test.sum()),'ほぼ同じ',int(near.sum()),'部品だけ',int((part&~test).sum())); print('練習',len(T),Counter(q[2] for q in T),len({q[1] for q in T}),'製品／検証',len(V),Counter(q[2] for q in V)); s=sorted(cnt.items(),key=lambda t:t[1]); print('学習の枚数が少ない順（学習・練習・検証・棚以外の写真）',s[:10],'中央',np.median([v[0] for v in cnt.values()])); print('練習問題が無い製品',[k for k in K if cnt[k][1]==0])
