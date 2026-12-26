"""「パーツ」写真（切り離した部品を並べた物）を、部品毎に分ける"""
import numpy as np,glob,sys
from PIL import Image,ImageDraw
from scipy import ndimage as nd
def bgmask(a,thr):
    # 背景色を大きなぼかしで推定（縁と、明るい所の中央値）
    f=a.astype(np.float32); h,w=f.shape[:2]; e=np.concatenate([f[:6].reshape(-1,3),f[-6:].reshape(-1,3),f[:,:6].reshape(-1,3),f[:,-6:].reshape(-1,3)]); m=np.median(e,0)
    bg=np.broadcast_to(m,f.shape).copy(); near=np.abs(f-m).sum(2)<60
    for _ in range(3):
        W=nd.gaussian_filter(near.astype(np.float32),40)+1e-3; bg=np.stack([nd.gaussian_filter(f[...,c]*near,40)/W for c in range(3)],2); near=np.abs(f-bg).sum(2)<30
    d=f-bg; ch=np.abs(d-d.mean(2,keepdims=True)).sum(2); return np.abs(d).sum(2)+ch*1.5,bg
def loose(a,thr=36,mn=250):
    d,_=bgmask(a,thr); g=nd.gaussian_filter(d,.8)>thr; g=nd.binary_closing(g,iterations=2); g=nd.binary_fill_holes(g)&(nd.gaussian_filter(d,2.5)>thr*.5); g=nd.binary_opening(g,iterations=1); l,n=nd.label(g,np.ones((3,3))); o=[]
    for i,s in enumerate(nd.find_objects(l)):
        m=l[s]==i+1
        if m.sum()<mn: continue
        if a[l==i+1].mean()>175 and np.ptp(a[l==i+1].mean(0))<25:  # 白い部品は地と似て中が欠けるので、塞ぐ
            p=12; z=np.pad(m,p); m=nd.binary_fill_holes(nd.binary_closing(z,iterations=9))[p:-p,p:-p]
        o.append((s[1].start,s[0].start,s[1].stop,s[0].stop,m))
    return o
if __name__=='__main__':
    for k in sys.argv[1:]:
        fs=sorted(glob.glob(f'parts_raw/{k}__*_j_*.jpg')); n=0; ims=[]
        for f in fs:
            a=np.asarray(Image.open(f).convert('RGB')); im=Image.fromarray(a).resize((a.shape[1]*3//2,a.shape[0]*3//2)); d=ImageDraw.Draw(im)
            for x0,y0,x1,y1,m in loose(a): d.rectangle([v*1.5 for v in (x0,y0,x1,y1)],outline='red'); d.text((x0*1.5+2,y0*1.5+1),str(n),fill='red',font_size=18); n+=1
            ims.append(im)
        W=Image.new('RGB',(max(sum(i.size[0] for i in ims[:3]),sum(i.size[0] for i in ims[3:])),max(i.size[1] for i in ims[:3])+max(i.size[1] for i in ims[3:])),'white'); x=0
        for i in ims[:3]: W.paste(i,(x,0)); x+=i.size[0]
        x=0
        for i in ims[3:]: W.paste(i,(x,max(j.size[1] for j in ims[:3]))); x+=i.size[0]
        W.save(f'v_{k}.png'); print(k,n,W.size)
