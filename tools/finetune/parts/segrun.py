"""ランナー写真を部品毎に分ける：地との差 → 枠（ランナー）の太さを量り、それより太い塊を部品とする（太さの倍率を数通り試し、候補を重ねて出す）"""
import sys,glob,numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
from skimage.morphology import skeletonize
from segloose import bgmask
def iou_(p,q): x=max(0,min(p[2],q[2])-max(p[0],q[0])); y=max(0,min(p[3],q[3])-max(p[1],q[1])); i=x*y; return i/((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-i+1e-6)
def runner(a,mn=450,ks=(1.3,1.8)):
    d,_=bgmask(a,46); f=nd.gaussian_filter(d,.8); hi=np.percentile(f,96); thr=max(15,min(60,.33*hi)); g=f>thr; g=nd.binary_closing(np.pad(g,3),iterations=2)[3:-3,3:-3]
    h,_n=nd.label(~g); ar=np.bincount(h.ravel()); ar[0]=10**9; g=g|((ar[h]<700)&(nd.gaussian_filter(d,3)>thr*.45)); dt=nd.distance_transform_edt(g); sk=skeletonize(g); v=dt[sk]; v=v[(v>2)&(v<9)]
    if len(v)<50: return []
    H,e=np.histogram(v,28,(2,9)); H=nd.gaussian_filter1d(H.astype(float),1.2); w=e[H.argmax()]+.125; D=max(a.shape[:2]); o=[]
    for k in ks:
        r=w*k; core=dt>r; l,n=nd.label(core)
        for i,b in enumerate(nd.find_objects(l)):
            p=int(r)+3; y0,x0=max(0,b[0].start-p),max(0,b[1].start-p); s=(slice(y0,b[0].stop+p),slice(x0,b[1].stop+p)); m=(nd.distance_transform_edt(l[s]!=i+1)<=r+.6)&g[s]; ys,xs=np.where(m)
            if len(ys)<mn: continue
            q=(x0+xs.min(),y0+ys.min(),x0+xs.max()+1,y0+ys.max()+1); W,Hh=q[2]-q[0],q[3]-q[1]
            if max(W,Hh)<32 or min(W,Hh)<13 or max(W,Hh)>.55*D or any(iou_(q,z)>.8 for z in o): continue
            o.append(q+(m[ys.min():ys.max()+1,xs.min():xs.max()+1],))
    return o
if __name__=='__main__':
    pass
