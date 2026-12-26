"""学習したモデルで、部品の対を付け直す。 relabel.py <名前> <キット…> → pl2/<キット>.npz（点だけ。切り抜きは pl/ を使う）"""
import sys,json,os,time,glob
n=sys.argv[1]; ks=sys.argv[2:]; sys.argv=['x',json.dumps(dict(name=n))]
import numpy as np,torch,torch.nn.functional as F
from pnet import Net
from pfeat import square
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(4); net=Net('dinov2_b14',168); net.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(f'pr/{n}.pt',map_location='cpu',weights_only=True).items()}); net.eval(); os.makedirs('pl2',exist_ok=True)
def enc(v):
    o=[]; od=np.argsort([a[1].sum() for a in v]); 
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for i in range(0,len(v),48): b=[v[j] for j in od[i:i+48]]; c,t,k=net.encode(torch.from_numpy(np.stack([a[0] for a in b])).permute(0,3,1,2).float(),torch.from_numpy(np.stack([a[1] for a in b])),k=100); m=100-t.shape[1]; o.append((c,F.pad(t,(0,0,0,m)),F.pad(k,(0,m))))
    inv=np.argsort(od); return tuple(torch.cat(x)[inv] for x in zip(*o))
def prep(k):
    z=np.load(f'pl/{k}.npz',allow_pickle=True); A,B=z['A'],z['B']; return k,[square(a[2],a[3],n=168,ang=g) for a in A for g in(0,90)],[square(b[2],b[3],n=168) for b in B],z['la'],z['lb']
ks=[k for k in ks if not os.path.exists(f'pl2/{k}.npz') and os.path.exists(f'pl/{k}.npz')]
with ThreadPoolExecutor(1) as ex:
    for k,V,W,la,lb in ex.map(prep,ks):
        t0=time.time(); a,b=enc(V),enc(W); na,nb=len(V)//2,len(W); cls=(a[0]@b[0].T).view(na,2,nb).amax(1); sh=torch.from_numpy(np.sqrt(((la[:,None,1:3]-lb[None,:,1:3])**2).sum(2)).clip(0,40)/40+np.abs(la[:,None,0]-lb[None,:,0]).clip(0,50)/80).float(); J=(cls-sh*.25).topk(min(40,nb),1).indices; S=torch.full((na,nb),-1.)
        with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
            for i in range(na): x,y=net.parts(tuple(v[2*i:2*i+2] for v in a),tuple(v[J[i]] for v in b)); S[i,J[i]]=((x+y).float()/2).amax(0)
        np.savez(f'pl2/{k}.npz',s=S.numpy(),cls=cls.numpy(),sh=sh.numpy()); print(k,na,nb,round(time.time()-t0),'s',flush=True)
