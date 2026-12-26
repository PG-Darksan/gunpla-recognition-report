"""未知の見分け（正しい測り方）：未知の問は、(近い) 正解と、その左右の双子を棚から抜く (遠い) 正解と同じキットの部品を全部抜く。どちらも抜いてから点を計算し直す"""
import sys,os
from fit import *
TH=float(os.environ.get('TW','.88'))
def twins(st='pdev'):
    from pfeat import square
    d=np.load(st+'.npz'); M=np.load(st+'_mask.npz')['c']; L=np.load(f'pm/{st}_sil.npz')['lc']; n=len(M); T=np.zeros((n,n),bool); A=[square(a,m,n=48)[1] for a,m in zip(d['C'],M)]
    for i in range(n):
        for j in range(n):
            if i!=j and d['kit'][i]==d['kit'][j] and np.hypot(*(L[i,1:3]-L[j,1:3]))<9 and abs(L[i,0]-L[j,0])<14: T[i,j]=max((A[i]&v).sum()/(A[i]|v).sum() for f in(A[j],A[j][:,::-1]) for v in(np.rot90(f,q) for q in range(4)))>TH
    return T
def evalu(ms,sel=None,verbose=True,st='pdev'):
    d=np.load(st+'.npz'); y,t,kit=d['y'],d['t'],d['kit']; k=kit[y]; X,N=feats(st,ms); 
    if sel: ix=[i for i,n in enumerate(N) if any(n.startswith(s) or n==s for s in sel)]; X=X[...,ix]; N=[N[i] for i in ix]
    Z=std(X,'raw'); S=np.zeros(X.shape[:2]); T=twins()|np.eye(len(kit),dtype=bool); 
    for g in np.unique(k): S[k==g]=Z[k==g]@train(Z[k!=g],y[k!=g])
    near=np.where(T[y],-1e9,S).max(1); far=np.where(kit[None]==k[:,None],-1e9,S).max(1); mx=S.max(1); hit=S.argmax(1)==y; r=dict(top1=hit.mean()*100,near=auc(mx,near),far=auc(mx,far),both=auc(mx,np.r_[near,far]))
    if verbose: print(f"{','.join(ms):28s} 正解率 {r['top1']:.1f}%  未知 AUC 近い {r['near']:.3f} 遠い {r['far']:.3f} 半々 {r['both']:.3f}",' '.join(f'{x[-2:]} {hit[t==x].mean()*100:.1f}' for x in('P-T1','P-T2','P-T3')),flush=True)
    return r,S
if __name__=='__main__':
    print('双子の組',int(twins().sum()//2)); [evalu(a.split(',')) for a in sys.argv[1:]]
