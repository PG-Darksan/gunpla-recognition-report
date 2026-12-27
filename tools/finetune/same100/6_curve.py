"""学習曲線の「学習側の損失」を測る為の問題を作る → curve_tr.npz
   検証用の問題と、製品・種類・数・加工の仕方を揃え、元の写真だけを学習に使った物に替える。2つの損失の差が、覚え過ぎの目安になる
   使い方：same100/3_sets.py の後に実行し、train.py の設定に "curve":"curve_tr.npz" を足す"""
import json,os,sys,numpy as np
sys.path[:0]=[os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import aug
from multiprocessing import Pool
D=json.load(open('sets.json')); R=json.load(open('rows.json')); X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); rng=np.random.default_rng(11); by={}
for i in D['train']: by.setdefault(R[i]['kit'],{}).setdefault(R[i]['role'],[]).append(i)
def pick(a,roles,n):
    b=by[D['kits'][a]]; L=[int(i) for r in roles for i in rng.permutation(b.get(r,[]))]; return [L[j%len(L)] for j in range(n)]
V=[q for q in D['Q'] if q[2]=='val']; S=[]
for a in sorted({q[1] for q in V}):
    n1,n2=(sum(q[1]==a and q[3]==t for q in V) for t in('T1','T2')); S+=[(i,a,t) for i in pick(a,('pose','view','other'),n1) for t in('T1','T3','T4')]+[(i,a,'T2') for i in pick(a,('close','pose','view'),n2)]
def mk(z):
    n,(i,a,t)=z; r=np.random.default_rng(n); x,y=np.asarray(X[i]),np.asarray(M[i])
    return x if t in('T1','T2') else np.asarray(aug.room(x,y,r,'val',.4,.8,10,(.75,1.15),(.8,1.),.0)) if t=='T3' else np.asarray(aug.room(x,y,r,'val',.28,.6,20,(.35,.85),(.5,.9),.35))
if __name__=='__main__':
    with Pool(4) as p: E=np.stack(p.map(mk,[(13000+n,s) for n,s in enumerate(S)],chunksize=16))
    np.savez('curve_tr.npz',x=E,k=np.array([s[1] for s in S]),t=np.array([s[2] for s in S])); assert {s[0] for s in S}<=set(D['train'])
    from collections import Counter; print('学習側',Counter(s[2] for s in S),'元の写真',len({s[0] for s in S}),'検証側',Counter(q[3] for q in V))
