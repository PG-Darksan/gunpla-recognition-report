"""学習した部品モデルで、問題の点を作る。 pnetfeat.py <問題> <名前>  → pm/<問題>_<名前>.npz（cls＝全体、late＝小片同士。問×棚×回転12。学習で表裏も教えてあるので反転は棚の向きに含めない）"""
import sys,json
st,n=sys.argv[1:3]; arch=sys.argv[3] if len(sys.argv)>3 else 'dinov2_b14'; size=int(sys.argv[4]) if len(sys.argv)>4 else 168; sys.argv=['x',json.dumps(dict(name=n,arch=arch,size=size))]
import ptrain,torch,numpy as np,time
from pnet import Net
torch.set_num_threads(4); net=Net(arch,size); net.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(f'pr/{n}.pt',map_location='cpu',weights_only=True).items()}); t=time.time(); S,d=ptrain.evalp(net,st,rot=12); np.savez(f'pm/{st}_{n}.npz',cls=S[...,0],late=S[...,1]); print(st,n,round(time.time()-t),'s',net.a.detach().numpy(),float(net.t.exp()),float(net.b))
