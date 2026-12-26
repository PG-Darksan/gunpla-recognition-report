"""重複と組またぎの似た製品を外し、棚と問題を固定の乱数で作る → test.npz/json・val.npz/json・curve.npz・train.json
   test：棚100製品（各3枚）、問題200問（1製品2問、T1〜T4 各50問）、棚に無い製品40問（棚の製品の色違い等20、別の系列20）
   val ：棚100製品、問題400問（1製品4問）、棚に無い製品。条件はここだけで決める"""
import json,numpy as np,collections,base
from multiprocessing import Pool
R=json.load(open('pick.json')); rows=json.load(open('rows.json')); X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); z=np.load('similar.npz'); C=z['C'].astype(np.float32); H=z['H'].astype(int); x=z['x'].astype(np.float32); k=z['k']>127; TI=('T1','T2','T3','T4')
sp=np.array([d['split'] for d in R]); col=np.stack([np.stack([x[i,j][k[i,j]].mean(0) for j in range(4)]).mean(0) for i in range(len(R))])
def dup(i,j):  # 人が見ても区別出来ない組（同じ製品の別の出品、寸法だけ違う物、名前だけ違う同じ色）
    if C[i,j]<.9: return False
    q=[(a-H[i,j])%4 for a in range(4)]; u=k[i]|k[j][q]; return np.abs(x[i]-x[j][q])[u].mean()<14 or (C[i,j]>.96 and np.abs(col[i]-col[j]).max()<12)
rng=np.random.default_rng(77); by=collections.defaultdict(list)
for i,r in enumerate(rows): by[r['kit']].append(i)
def uniq(s,against=(),lim=9.):
    o=[]
    for i in np.where(sp==s)[0]:
        if any(dup(i,j) or dup(j,i) for j in o+list(against)) or any(C[i,j]>lim for j in against): continue
        o.append(int(i))
    return o
te=uniq('test'); un=uniq('unknown',te,.96); va=uniq('val',te+un,.96); print('重複を外した後',len(te),len(un),len(va))
def split(L,n):  # 棚 n 製品と、棚に載せない残り。残りは、棚に同じ系列（色違い等）が有る物だけ
    p=[int(v) for v in rng.permutation(L)]; cat,out=[],[]; seen=collections.Counter(); need=len(L)-n
    for i in p:
        if len(out)<need and seen[R[i]['fam']]>=2: out.append(i)
        else: cat.append(i); seen[R[i]['fam']]+=1
    return cat[:n],[i for i in out if any(R[j]['fam']==R[i]['fam'] for j in cat[:n])]
tc,ts=split(te,100); vc,vs=split(va,100); tu=ts[:20]+un[:40-len(ts[:20])]; vu=vs[:40]
ev=te+un+va; tr=[int(i) for i in np.where(sp=='train')[0] if C[i,ev].max()<=.96 and not any(dup(i,j) for j in np.where(C[i]>.9)[0] if sp[j]!='train')]
keep=[]
for i in tr:  # 学習側の重複も1つにする（同じ物に別の正解を付けない）
    if not any(dup(i,j) for j in np.where(C[i]>.9)[0] if j in set(keep)): keep.append(i)
tr=keep; assert not {R[i]['fam'] for i in tr}&{R[i]['fam'] for i in ev}; assert not {R[i]['fam'] for i in te+un}&{R[i]['fam'] for i in va}
cat=lambda i:[r for r in by[i] if rows[r]['role']=='cat']; qs=lambda i:[r for r in by[i] if rows[r]['role']=='q']
def questions(kits,unk,per,seed):
    g=np.random.default_rng(seed); Q=[]
    for n,a in enumerate(g.permutation(len(kits))):
        t=[n%4,(n+1+n//4%3)%4] if per==2 else range(4); p=g.permutation(qs(kits[a])); Q+=[(int(p[j]),int(a),TI[v]) for j,v in enumerate(t)]
    return Q+[(int(g.permutation(qs(i))[0]),-1-i,TI[n%4]) for n,i in enumerate(unk)]
def mk(a): j,(r,_,t),s,seed=a; return base.tier(np.asarray(X[r]),np.asarray(M[r]),t,np.random.default_rng((seed,j)),s)
def build(name,kits,unk,per,s,seed,p):
    Q=questions(kits,unk,per,seed); E=np.stack(p.map(mk,[(j,q,s,seed) for j,q in enumerate(Q)],chunksize=8)); np.savez(f'{name}.npz',C=np.stack([X[r] for i in kits for r in cat(i)]),Q=E)
    json.dump(dict(kits=[R[i] for i in kits],unknown=[dict(R[i],sibling=any(R[j]['fam']==R[i]['fam'] for j in kits)) for i in unk],Q=[(r,a if a>=0 else -1,t) for r,a,t in Q],split=s),open(f'{name}.json','w'),ensure_ascii=False); print(name,len(kits),'製品',len({R[i]['fam'] for i in kits}),'系列',collections.Counter((t,a>=0) for _,a,t in Q),flush=True)
if __name__=='__main__':
    with Pool(4) as p:
        build('test',tc,tu,2,'test',11,p); build('val',vc,vu,4,'val',12,p); ck=[int(i) for i in rng.permutation(tr)[:60]]; build('curve_tr',ck,[],4,'train',13,p)
    json.dump(dict(kits=tr,imgs={str(i):by[i] for i in tr},n=len(tr)),open('train.json','w')); print('学習',len(tr),'製品',len({R[i]['fam'] for i in tr}),'系列',sum(len(by[i]) for i in tr),'枚')
    B=json.load(open('bg/list.json'))['split']; assert not set(B['train'])&set(B['val']) and not set(B['test'])&set(B['train']+B['val'])
