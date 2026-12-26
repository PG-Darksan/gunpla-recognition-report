"""部品の点数の合わせ方を決める（練習問題だけ）。キット単位で抜いて学ぶ（4分割）。 使い方： fit.py モデル,モデル"""
from peval import *
import sys,torch
def feats(st,models):
    s=np.load(f'pm/{st}_sil.npz'); ab,L=color(st); X=[s['iou'],np.exp(-(ab/8)**2),-np.minimum(ab,40)/10,-np.minimum(L,50)/10]; N=['輪郭','色近い','色差','明るさ差']
    for m in models:
        F=np.load(f'pm/{st}_{m}.npz')
        for k in F.files: a=F[k].astype(np.float32); X.append(a.max(2)); N.append(m+k)
    return np.stack(X,-1).astype(np.float32),N
def train(X,y,l2=.02,steps=300):  # X: 問×棚×特徴（標準化済み）
    X=torch.tensor(X); y=torch.tensor(y); w=torch.zeros(X.shape[-1],requires_grad=True); o=torch.optim.LBFGS([w],max_iter=steps,line_search_fn='strong_wolfe')
    def c():
        o.zero_grad(); l=torch.nn.functional.cross_entropy(X@w,y)+l2*(w**2).sum()/2; l.backward(); return l
    o.step(c); return w.detach().numpy()
def std(X,mode):
    if mode=='z': return (X-X.mean(1,keepdims=True))/(X.std(1,keepdims=True)+1e-6)
    return (X-X.mean((0,1)))/X.std((0,1))
if __name__=='__main__':
    d=np.load('pdev.npz'); y,t,k=d['y'],d['t'],d['kit']; ks=k if len(k)==len(y) else k[y]; X,N=feats('pdev',sys.argv[1].split(','))
    for mode in ('raw','z'):
        Z=std(X,mode); S=np.zeros(X.shape[:2],np.float32)
        for g in np.unique(ks): tr=ks!=g; S[ks==g]=Z[ks==g]@train(Z[tr],y[tr])
        show(f'学んだ合わせ方 {mode}',S,y,t); w=train(Z,y); print('  ',' '.join(f'{n}:{v:.2f}' for n,v in zip(N,w)))
        show(f'  5候補相当（同色優先）' ,S,y,t) if 0 else None
