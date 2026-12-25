"""以前の評価問題（型番100問＋未知20問）を、再学習したモデルで解く。棚は100製品×3視点。前処理は学習時と同じ（288px の正方形、余白は縁の色）"""
import json,sys,os,numpy as np,torch,torch.nn.functional as F,zoo
from PIL import Image
L=sys.argv[1]; N=288; BF16='amx_bf16' in open('/proc/cpuinfo').read(); torch.set_num_threads(int(os.environ.get('TH','4')))
def load(p):
    im=Image.open(p).convert('RGB'); k=N/max(im.size); im=im.resize((max(1,round(im.size[0]*k)),max(1,round(im.size[1]*k))),Image.BICUBIC) if max(im.size)!=N else im; a=np.asarray(im)
    e=np.concatenate([a[:4].reshape(-1,3),a[-4:].reshape(-1,3),a[:,:4].reshape(-1,3),a[:,-4:].reshape(-1,3)]); A=np.empty((N,N,3),np.uint8); A[:]=np.median(e,0).astype(np.uint8); y=(N-a.shape[0])//2; x=(N-a.shape[1])//2; A[y:y+a.shape[0],x:x+a.shape[1]]=a; return A
K=[f'K{i:03d}' for i in range(1,101)]; U=[f'U{i:03d}' for i in range(1,21)]
files=[f'catalog_v{v}/{k}' for v in (1,2,3) for k in K]+[f'eval/{k}' for k in K]+[f'unknown/{u}' for u in U]
if __name__=='__main__':
    A=torch.from_numpy(np.stack([load(f'{L}/{f}.webp') for f in files])).permute(0,3,1,2).float()
    for spec in sys.argv[2:]:  # 名前=モデル[:重み]
        name,rest=spec.split('='); arch,_,w=rest.partition(':'); m,norm=zoo.build(arch)
        if w: m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(w,map_location='cpu',weights_only=True).items()})
        m.eval(); mean=torch.tensor(norm[0]).view(1,3,1,1)*255; std=torch.tensor(norm[1]).view(1,3,1,1)*255; o=[]
        with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16,enabled=BF16):
            for s in range(0,len(A),60): a=F.interpolate(A[s:s+60],size=(224,224),mode='bicubic',antialias=True,align_corners=False).clamp(0,255); o.append(F.normalize(m((a-mean)/std).float(),dim=-1))
        np.save(f'runs/legacy_{name}.npy',torch.cat(o).numpy()); print(name,'ok',flush=True)
