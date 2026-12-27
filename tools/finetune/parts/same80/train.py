"""部品の照合を、本番と同じ80部品の別の写真で学ぶ。 same80/train.py '{"name":"sA","loose":false}'
   写真は views.pkl（本番80部品。棚・枠付きの別写真・切り離した別写真）と rest.pkl（同じ4製品の、問題に出ない部品の対）。本番の問題の写真は入っていない
   loose=false：切り離した別写真を使わない（それを問題にした練習 pvar で、学習の長さを決める為）。計算の部分は ptrain.py と同じ"""
import sys,os,json,time,pickle
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ptrain,numpy as np,torch,torch.nn.functional as F
C=ptrain.C; O=json.loads(sys.argv[1]); USE=O.get('loose',True); EV=O.get('evalsets',['pvar','pdev'])
REST=json.load(open('same80_pairs.json'))['rest']  # 目で見て正しいと確かめた対
def load():
    """[(色の組 → 写真の一覧)]。同じ部品でも色の違う製品の写真は、別の組にして、組の中だけで対を作る"""
    V=pickle.load(open('views.pkl','rb')); R=pickle.load(open('rest.pkl','rb')); L=[]
    for p,v in V.items():
        g={}
        for k,s,a,m in v:
            if k.startswith('loose') and not USE: continue
            g.setdefault(s.split('_')[0].split('#')[0] if k.endswith(':c') else '',[]).append(('q' if k.startswith('loose') else 'c',(None,None,a,m)))
        L.append((p,[x for x in g.values() if len(x)>1]))
    for k,I in REST.items():
        for i in I: a,b=R[k][i]; L.append((f'{k}{i}',[[('q',(None,None,a[2],a[3])),('c',(None,None,b[2],b[3]))]]))
    return L
def med(x): return np.median(x[2][x[3]],0)
def twin(a,b):
    m,n=ptrain.small(a[3]),ptrain.small(b[3]); o=max((m&v).sum()/max(1,(m|v).sum()) for f in(n,n[:,::-1]) for v in(np.rot90(f,q) for q in range(4))); return bool(o>.84 and np.abs(med(a)-med(b)).sum()<45)
class DS(torch.utils.data.Dataset):
    def __init__(s,D): s.D=D
    def __len__(s): return C['steps']
    def __getitem__(s,i):
        r=np.random.default_rng((C['seed'],i)); view=ptrain.view; ids=r.permutation(len(s.D))[:C['B']]; Q=[];K=[];S=[]
        for j in ids:
            G=s.D[j][1]; g=G[0] if len(G)==1 or r.random()<.7 else G[int(r.integers(1,len(G)))]; lo=[x for t,x in g if t=='q']; fr=[x for t,x in g if t=='c']
            b=fr[int(r.integers(len(fr)))] if fr else lo[0]; o=[x for x in (lo if lo and (r.random()<.7 or len(fr)<2) else fr) if x is not b]; a=o[int(r.integers(len(o)))] if o else b
            if r.random()<C['selfp']: a=b
            Q.append(view(a,r,'q')); K.append(view(b,r,'c')); S.append((a,b))
        for n in r.permutation(len(ids))[:C['neg']]: K.append(view(S[n][1],r,'c',True))
        T=np.zeros((len(ids),len(K)),bool)
        for x in range(len(ids)):
            for y in range(len(ids)):
                if x<y: T[x,y]=T[y,x]=twin(S[x][1],S[y][1])
        return tuple(torch.from_numpy(np.stack(v)) for v in([q[0] for q in Q],[q[1] for q in Q],[q[0] for q in K],[q[1] for q in K]))+(torch.from_numpy(T),)
if __name__=='__main__':
    torch.set_num_threads(C['th']); torch.manual_seed(C['seed']); from pnet import Net; from peval import show; D=load(); print(C['name'],'部品',len(D),'写真',sum(len(g) for _,G in D for g in G),flush=True); net=Net(C['arch'],C['size']); C['init'] and net.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(f"pr/{C['init']}.pt",map_location='cpu',weights_only=True).items()}); net.train()
    H=[p for n,p in net.named_parameters() if not n.startswith('m.')]; B=[p for n,p in net.named_parameters() if n.startswith('m.') and not any(n.startswith(f'm.blocks.{i}.') for i in range(C['freeze'])) and not n.startswith(('m.patch_embed','m.pos_embed','m.cls'))]; ids={id(p) for p in H+B}
    for p in net.parameters(): p.requires_grad_(id(p) in ids)
    o=torch.optim.AdamW([dict(params=B,lr=C['lr'],weight_decay=.05),dict(params=H,lr=1e-3,weight_decay=0)]); L0=[g['lr'] for g in o.param_groups]; t0=time.time(); sp=[]; os.makedirs('pr',exist_ok=True)
    def ev(st):
        for e in EV: S,d=ptrain.evalp(net,e,rot=4); a=net.a.detach().numpy(); show(f"{C['name']} {st}歩 {e}",(S*a).sum(-1).max(2),d['y'],d['t'])
        torch.save({k:v.half() if v.is_floating_point() else v for k,v in net.state_dict().items()},f"pr/{C['name']}.pt")
    if O.get('ev0'): ev(0)
    for st,(qa,qm,ka,km,T) in enumerate(torch.utils.data.DataLoader(DS(D),batch_size=None,num_workers=1,prefetch_factor=4)):
        f=min(1,(st+1)/25)*(.5*(1+np.cos(np.pi*st/C['steps']))*.95+.05)
        for g,l in zip(o.param_groups,L0): g['lr']=l*f
        with torch.autocast('cpu',torch.bfloat16): q=net.encode(qa.permute(0,3,1,2).float(),qm,C['k'],C['freeze']); c=net.encode(ka.permute(0,3,1,2).float(),km,C['k'],C['freeze']); s=net.sim(q,c)
        s=s.float()*net.t.exp(); n=len(q[0]); y=torch.arange(n); x=s.masked_fill(T,-1e4); l1=(F.cross_entropy(x,y)+F.cross_entropy(x[:,:n].T,y))/2; lab=torch.zeros_like(s); lab[y,y]=1; w=(~T).float(); bce=F.binary_cross_entropy_with_logits(s+net.b,lab,reduction='none')*w; l2=(bce*lab).sum()/n+(bce*(1-lab)).sum()/n
        (l1+C['cw']*l2).backward(); torch.nn.utils.clip_grad_norm_(H+B,1.); o.step(); o.zero_grad(set_to_none=True); sp.append((l1.item(),l2.item(),(x.argmax(1)==y).float().mean().item()))
        if st%25==0: print(C['name'],st,'損失 %.3f %.3f 当たり %.2f'%tuple(np.mean(sp[-25:],0)),round(time.time()-t0),'s',flush=True)
        if (st+1)%C['ev']==0: ev(st+1)
    print('学習時間',round(time.time()-t0),'s')
