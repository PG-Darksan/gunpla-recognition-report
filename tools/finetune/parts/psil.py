"""輪郭の重なり（回転5度刻み・表裏）と、色の近さ。 psil.py <問題>"""
import sys,os,numpy as np,torch
from PIL import Image
from scipy import ndimage as nd
from skimage.color import rgb2lab
def norm(m,ang=0,flip=False,n=64):
    ys,xs=np.where(m); r=np.sqrt(m.sum()); im=Image.fromarray((m*255).astype(np.uint8)); cx,cy=xs.mean()+.5,ys.mean()+.5
    if flip: im=im.transpose(Image.FLIP_LEFT_RIGHT); cx=m.shape[1]-cx
    s=2.9*r; t=np.deg2rad(ang); c,s_=np.cos(t),np.sin(t); k=s/n; return np.asarray(im.transform((n,n),Image.AFFINE,(k*c,-k*s_,cx-k*n/2*(c-s_),k*s_,k*c,cy-k*n/2*(s_+c)),Image.BILINEAR)).astype(np.float32)/255
def lab(a,m):
    e=nd.binary_erosion(m,iterations=3); e=e if e.sum()>40 else nd.binary_erosion(m); e=e if e.sum()>10 else m; p=rgb2lab(a[e][None].astype(np.uint8))[0]; return np.concatenate([np.median(p,0),np.percentile(p,[20,80],0).flatten()])
if __name__=='__main__':
    os.makedirs('pm',exist_ok=True); st=sys.argv[1]; z=np.load(st+'.npz'); M=np.load(st+'_mask.npz'); q=torch.from_numpy(np.stack([norm(m) for m in M['q']])).flatten(1); V=[norm(m,g,f) for m in M['c'] for f in(False,True) for g in range(0,360,5)]; c=torch.from_numpy(np.stack(V)).flatten(1); I=q@c.T; iou=I/(q.pow(2).sum(1)[:,None]+c.pow(2).sum(1)[None]-I); iou=iou.view(len(q),len(M['c']),2,72); lq=np.stack([lab(a,m) for a,m in zip(z['Q'],M['q'])]); lc=np.stack([lab(a,m) for a,m in zip(z['C'],M['c'])])
    np.savez(f'pm/{st}_sil.npz',iou=iou.amax((2,3)).numpy(),same=iou[:,:,0].amax(2).numpy(),mir=iou[:,:,1].amax(2).numpy(),lq=lq,lc=lc); print('ok',iou.shape)
