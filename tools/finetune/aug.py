"""学習用の加工と、評価用の難条件（T3 背景差し替え・T4 画質劣化）"""
import os
import io,glob,numpy as np
from PIL import Image,ImageFilter,ImageEnhance
S=os.path.join(os.environ.get('FT_WORK','.'),'dl_bg','imagenette2-160','')
BG={'train':sorted(glob.glob(S+'train/*/*.JPEG')),'val':sorted(glob.glob(S+'val/*/*.JPEG'))}
def background(rng,split,n):
    im=Image.open(BG[split][rng.integers(len(BG[split]))]).convert('RGB'); w,h=im.size; k=n/min(w,h)*rng.uniform(1,1.4); im=im.resize((max(n,int(w*k)),max(n,int(h*k))),Image.BILINEAR)
    x=rng.integers(im.size[0]-n+1); y=rng.integers(im.size[1]-n+1); im=im.crop((x,y,x+n,y+n)); return im.transpose(Image.FLIP_LEFT_RIGHT) if rng.random()<.5 else im
def composite(a,m,rng,split,smin=.6,smax=1.,rot=0):
    n=a.shape[0]; im=Image.fromarray(a); al=Image.fromarray(m)
    if rot:
        r=rng.uniform(-rot,rot); im=im.rotate(r,Image.BILINEAR); al=al.rotate(r,Image.BILINEAR)
    ys,xs=np.where(np.asarray(al)>100)
    if len(ys)<200: return im
    b=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); im=im.crop(b); al=al.crop(b); s=rng.uniform(smin,smax)*n/max(im.size); sz=(max(8,int(im.size[0]*s)),max(8,int(im.size[1]*s)))
    im=im.resize(sz,Image.BILINEAR); al=al.resize(sz,Image.BILINEAR); g=background(rng,split,n)
    g.paste(im,(int(rng.integers(n-sz[0]+1)),int(rng.integers(n-sz[1]+1))),al); return g
def cast(im,rng,s=.15,lo=.75,hi=1.25):
    x=np.asarray(im).astype(np.float32)*rng.uniform(1-s,1+s,3).astype(np.float32)*rng.uniform(lo,hi); im=Image.fromarray(x.clip(0,255).astype(np.uint8))
    return ImageEnhance.Contrast(im).enhance(rng.uniform(.8,1.2))
def degrade(im,rng,lo,hi,qlo,qhi):
    n=im.size[0]; k=int(rng.integers(lo,hi)); im=im.filter(ImageFilter.GaussianBlur(rng.uniform(0,1.2))).resize((k,k),Image.BILINEAR)
    b=io.BytesIO(); im.save(b,'JPEG',quality=int(rng.integers(qlo,qhi))); return Image.open(b).convert('RGB').resize((n,n),Image.BICUBIC)
def occlude(im,rng,lo,hi):
    n=im.size[0]; A=np.array(im); ar=rng.uniform(lo,hi)*n*n; r=np.exp(rng.uniform(-.7,.7)); h=min(n-1,int((ar*r)**.5)); w=min(n-1,int((ar/r)**.5)); y=rng.integers(n-h); x=rng.integers(n-w); A[y:y+h,x:x+w]=rng.integers(0,255,3); return Image.fromarray(A)
def tier(a,m,t,rng):
    if t in('T1','T2'): return a
    if t=='T3': return np.asarray(cast(composite(a,m,rng,'val',.6,.95),rng))
    im=composite(a,m,rng,'val',.6,.95,rot=15); return np.asarray(degrade(occlude(cast(im,rng,.2,.45,1.),rng,.04,.12),rng,96,160,25,60))
def rrc(im,rng,size,smin):
    n=im.size[0]; ar=rng.uniform(smin,1)*n*n; r=np.exp(rng.uniform(-.25,.25)); w=min(n,int((ar*r)**.5)); h=min(n,int((ar/r)**.5)); x=rng.integers(n-w+1); y=rng.integers(n-h+1)
    return im.resize((size,size),Image.BICUBIC,box=(x,y,x+w,y+h))
def train_aug(a,m,rng,size,level):
    if level=='none': return Image.fromarray(a).resize((size,size),Image.BICUBIC)
    if level=='weak': im=rrc(Image.fromarray(a),rng,size,.5)
    else:
        bg = level in('strong','bg'); deg = level in('strong','deg')
        im=composite(a,m,rng,'train',.5,1.,rot=20 if rng.random()<.5 else 0) if bg and rng.random()<.5 else Image.fromarray(a)
        im=rrc(im,rng,size,.35)
        if deg:
            im=cast(im,rng,.2,.4,1.3)
            if rng.random()<.3: im=occlude(im,rng,.03,.2)
            if rng.random()<.35: im=degrade(im,rng,int(size*.25),int(size*.7),15,70)
    return im.transpose(Image.FLIP_LEFT_RIGHT) if rng.random()<.5 else im
