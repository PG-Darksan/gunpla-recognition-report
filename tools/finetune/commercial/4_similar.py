"""全製品を同じ4方向（0・90・180・270度）で比べ、見分けの付かない重複と、組をまたぐ良く似た製品を探す → similar.npz"""
import json,sys,csv,gzip,numpy as np,base,zoo,torch,importlib,collections
from concurrent.futures import ProcessPoolExecutor
one=importlib.import_module('2_photos').one
if __name__=='__main__':
    R=json.load(open('pick.json')); S=collections.defaultdict(dict)
    for r in csv.DictReader(gzip.open('abo/spins.csv.gz','rt')): S[r['spin_id']][int(r['azimuth'])]=r['path']
    J=[(k*4+j,S[d['spin']][a]) for k,d in enumerate(R) for j,a in enumerate((0,18,36,54))]; X=np.zeros((len(J),288,288,3),np.uint8); M=np.zeros((len(J),288,288),np.uint8)
    with ProcessPoolExecutor(24) as p:
        for i,x,m in p.map(one,J,chunksize=16): X[i]=x; M[i]=m
    print('写真',len(J),flush=True); torch.set_num_threads(4); m,_=zoo.build('siglip2_b16'); m.eval(); F=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for s in range(0,len(X),64): a=torch.from_numpy(X[s:s+64]).permute(0,3,1,2).float(); a=torch.nn.functional.interpolate(a,size=(224,224),mode='bicubic',antialias=True).clamp(0,255)/127.5-1; F.append(torch.nn.functional.normalize(m(a).float(),dim=1))
    F=torch.cat(F).view(len(R),4,-1); n=len(R); C=torch.zeros(n,n); H=torch.zeros(n,n,dtype=torch.uint8)
    for h in range(4): c=torch.einsum('ikd,jkd->ij',F,F.roll(h,1))/4; H[c>C]=h; C=torch.maximum(C,c)
    import cv2; x=np.stack([cv2.resize(v,(96,96),interpolation=cv2.INTER_AREA) for v in X]).reshape(n,4,96,96,3); k=np.stack([cv2.resize(v,(96,96),interpolation=cv2.INTER_AREA) for v in M]).reshape(n,4,96,96)
    np.savez('similar.npz',C=C.numpy().astype(np.float16),H=H.numpy(),x=x,k=k); print('済み')
