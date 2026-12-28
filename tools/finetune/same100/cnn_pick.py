"""再学習した CNN（cnn.py）の採点。見せ方と組は練習問題だけで決め、その後 `final` で本番の100問を1回だけ解く
   python cnn_pick.py <名前>…　→ cnn_choice.json　／　python cnn_pick.py final　→ cnn_final.json
   見せ方：whole＝写真全体、crop＝open/locate.py が求めた製品の辺りの拡大、both＝2つの分類の点（確率）の平均
   参考に、同じ重みの特徴で棚の写真を検索した時（search）と、画像検索の組（MATCH に match/ の場所）に足した時も測る"""
import json,os,sys,itertools,numpy as np,torch
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[H,os.path.join(H,'open'),os.path.join(H,'same100')]
import cnn,match
VIEW=('whole','crop','both'); PAIR=('l_vit_l16','l_siglip2_g16')
def data(st): P=json.load(open(st+'.json')); return np.array([x[1] for x in P['Q']]),np.array([x[2] for x in P['Q']])
def run(st,n):
    """分類の確率（問×見せ方×100製品）と、特徴での検索の点。1回計算したら残す"""
    f=f'cnnout/{st}_{n}.npz'; os.makedirs('cnnout',exist_ok=True)
    if not os.path.exists(f):
        m,norm=cnn.network(json.load(open(f'runs/{n}.json'))['cfg']['model']); m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(f'runs/{n}.pt',weights_only=True).items()}); z=np.load(st+'.npz'); Q=z['Q']; A=match.crops(Q,np.load(st+'_box.npy'))
        (a,fa),(b,fb),(_,c)=(cnn.predict(m,norm,x) for x in(Q,A,z['C'])); p,q=(torch.tensor(x).softmax(1).numpy() for x in(a,b)); S=[(x@c.T).reshape(len(x),100,3).max(2) for x in(fa,fb)]; np.savez(f,p=np.stack([p,q,(p+q)/2]),s=np.stack([*S,(S[0]+S[1])/2]))
    return np.load(f)
def ci(ok,T): g=np.random.default_rng(0); b=[ok[T==t][g.integers(0,(T==t).sum(),(4000,(T==t).sum()))].mean(1) for t in cnn.TI]; return [round(float(v),1) for v in np.percentile(np.mean(b,0)*100,[2.5,97.5])]
def row(n,s,q,T): ok=s.argmax(1)==q; t=cnn.tiers(s,q,T); print(f'{n:52s} {np.mean(t):5.1f}% {ci(ok,T)} {[round(v,1) for v in t]} 正解 {int(ok.sum())}/{len(ok)}',flush=True); return dict(name=n,top1=float(np.mean(t)),ci=ci(ok,T),tiers=t,ok=[int(v) for v in ok],answer=[int(v) for v in s.argmax(1)])
def combo(st,c,v): return sum(run(st,n)['p'][v] for n in c)/len(c)
def mixed(st,c,v):
    z=lambda s:(s-s.mean(1,keepdims=True))/s.std(1,keepdims=True); L=[z(np.load(f"{os.environ['MATCH']}/{st}_{n}.npy")) for n in PAIR]+[z(np.log(run(st,n)['p'][v]+1e-6)) for n in c]; return sum(L)/len(L)
def table(st,B):
    q,T=data(st); k=T!='U'; q,T=q[k],T[k]; R=[row(f"選んだ組 {'+'.join(B['best'])} {VIEW[B['view']]}",combo(st,B['best'],B['view'])[k],q,T)]
    for n in B['names']: R+=[row(f'{n} 分類 {VIEW[v]}',run(st,n)['p'][v][k],q,T) for v in range(3)]+[row(f'{n} 検索 {VIEW[v]}',run(st,n)['s'][v][k],q,T) for v in range(3)]
    if 'MATCH' in os.environ: R+=[row('画像検索の組（参考）',mixed(st,[],0)[k],q,T),row('画像検索の組＋選んだCNN',mixed(st,B['best'],B['view'])[k],q,T)]
    return R
if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]!='final':
        q,T=data('prox'); N=sys.argv[1:]; O=sorted(((float(np.mean(cnn.tiers(combo('prox',c,v),q,T))),-len(c),c,v) for r in range(1,len(N)+1) for c in itertools.combinations(N,r) for v in range(3)),reverse=True); B=dict(names=N,best=O[0][2],view=O[0][3],all=O); print(*O[:8],sep='\n'); B['rows']=table('prox',B); json.dump(B,open('cnn_choice.json','w'),ensure_ascii=False)
    else: assert not os.path.exists('cnn_final.json'),'本番は1回だけ解く'; json.dump(table('legacy100',json.load(open('cnn_choice.json'))),open('cnn_final.json','w'),ensure_ascii=False)
