"""部品の練習問題を作る。本番と同じ形：260px、P-T1 スタジオ（回転なし）、P-T2 明るいマット＋任意回転、P-T3 作業台＋任意回転"""
import pickle,numpy as np
from PIL import Image,ImageFilter,ImageDraw
from scipy import ndimage as nd
P=[p for p in pickle.load(open('pairs.pkl','rb')) if (p['kit'],p['id']) not in {('hg__h232',31),('hg__h232',40),('hg__h232',75)}]
def frame(im,n=260,pad=8,bg=(245,244,240)):
    W=Image.new('RGB',(n,n),bg); k=(n-2*pad)/max(im.size); im=im.resize((max(1,round(im.size[0]*k)),max(1,round(im.size[1]*k))),Image.LANCZOS); W.paste(im,((n-im.size[0])//2,(n-im.size[1])//2)); return np.asarray(W)
def back(t,r,n=244):
    yy,xx=np.mgrid[0:n,0:n]
    if t=='P-T2': a=np.empty((n,n,3),np.float32); a[:]=r.uniform(200,232)+r.uniform(-10,10,3); a+=((xx+yy)/(2*n)-.5)[...,None]*r.uniform(-24,24); a+=r.normal(0,1.5,a.shape); return Image.fromarray(a.clip(0,255).astype(np.uint8))
    k=r.integers(4)
    if k==0: a=np.empty((n,n,3),np.float32); a[:]=(20,100,75)+r.uniform(-12,12,3); d=int(r.integers(20,34)); a[::d]=a[::d]*.4+130; a[:,::d]=a[:,::d]*.4+130
    elif k==1: a=np.empty((n,n,3),np.float32); a[:]=r.uniform(28,50); d=int(r.integers(18,28)); a[::d]+=14; a[:,::d]+=14
    elif k==2:
        f=np.sin(yy/r.uniform(3,7)+np.sin(xx/60+r.uniform(0,6))*1.2)*10+np.sin(yy/19)*8; a=np.stack([140+f,95+f*.8,55+f*.6],2).astype(np.float32); a[int(r.integers(60,190))]=(60,40,25)
    else:
        a=np.empty((n,n,3),np.float32); a[:]=(190,180,162); m=xx<n*r.uniform(.3,.7)+(n/2-yy)*r.uniform(-.5,.5); a[m]=r.uniform((30,70,110),(60,130,150)); a[::14]+=8
    return Image.fromarray((a+r.normal(0,3,a.shape)).clip(0,255).astype(np.uint8))
def query(p,t,r):
    s=np.asarray(Image.open(p['src']).convert('RGB')); x0,y0,x1,y1=p['box']; h,w=s.shape[:2]; m=np.zeros((h,w),np.float32); m[y0:y1,x0:x1]=p['mask']; S=int(max(x1-x0,y1-y0)*(r.uniform(1.5,2.0))); cx,cy=(x0+x1)//2,(y0+y1)//2
    if t=='P-T1':  # 元の写真の地をそのまま使う。隣の部品は地の色で消す
        bg=np.median(s[(nd.gaussian_filter(m,6)>.01)&(nd.binary_dilation(m>0,iterations=3)==0)].reshape(-1,3),0); a=np.empty((S,S,3),np.float32); a[:]=bg; q=np.zeros((S,S),np.float32); X,Y=cx-S//2,cy-S//2; u0,v0=max(0,X),max(0,Y); u1,v1=min(w,X+S),min(h,Y+S); q[v0-Y:v1-Y,u0-X:u1-X]=m[v0:v1,u0:u1]; al=nd.gaussian_filter(nd.binary_dilation(q>0,iterations=2).astype(np.float32),.8)[...,None]; b=a.copy(); b[v0-Y:v1-Y,u0-X:u1-X]=s[v0:v1,u0:u1]; return frame(Image.fromarray((b*al+a*(1-al)).astype(np.uint8)))
    e=int(r.integers(0,3)); mm=nd.binary_dilation(m>0,iterations=e) if e else m>0; c=8; X0,Y0,X1,Y1=max(0,x0-c),max(0,y0-c),min(w,x1+c),min(h,y1+c); im=Image.fromarray(s[Y0:Y1,X0:X1]); al=Image.fromarray((mm[Y0:Y1,X0:X1]*255).astype(np.uint8)); k=244/S; sz=(max(4,round(im.size[0]*k)),max(4,round(im.size[1]*k))); im=im.resize(sz,Image.LANCZOS); al=al.resize(sz,Image.LANCZOS); an=r.uniform(-180,180); im=im.rotate(an,Image.BICUBIC,expand=True); al=al.rotate(an,Image.BICUBIC,expand=True)
    g=back(t,r); o=((244-im.size[0])//2+int(r.integers(-8,9)),(244-im.size[1])//2+int(r.integers(-8,9))); sh=Image.new('L',(244,244)); sh.paste(al,(o[0]+3,o[1]+4)); sh=np.asarray(sh.filter(ImageFilter.GaussianBlur(4))).astype(np.float32)/255*.4; g=Image.fromarray((np.asarray(g)*(1-sh[...,None])).astype(np.uint8)); a=np.asarray(im).astype(np.float32); f=r.uniform(.82,1.1)+r.uniform(-.04,.04,3) if t=='P-T3' else r.uniform(.94,1.05)+r.uniform(-.02,.02,3); g.paste(Image.fromarray((a*f).clip(0,255).astype(np.uint8)),o,al); return frame(g)
if __name__=='__main__':
    C=np.stack([frame(Image.fromarray(p['runner'])) for p in P]); Q=[];K=[]
    for i,p in enumerate(P):
        for t in ('P-T1','P-T2','P-T3'): Q.append(query(p,t,np.random.default_rng(i*7+{'P-T1':1,'P-T2':2,'P-T3':3}[t]))); K.append((i,t))
    np.savez('pdev.npz',C=C,Q=np.stack(Q),y=np.array([k[0] for k in K]),t=np.array([k[1] for k in K]),kit=np.array([p['kit'] for p in P])); print(C.shape,len(Q))
    W=Image.new('RGB',(12*130,8*130)); [W.paste(Image.fromarray(Q[j]).resize((128,128)),((n%12)*130,(n//12)*130)) for n,j in enumerate(range(0,288,3))]; 
    W=Image.new('RGB',(24*100,12*100)); [W.paste(Image.fromarray(q).resize((98,98)),((n%24)*100,(n//24)*100)) for n,q in enumerate(Q)]; W.save('pdev.png')
