"""輪郭強調。以前のレポートの5種類（赤い輪郭線、赤い四角、背景を暗くして輪郭線、背景を暗くするだけ、輪郭の外側を暗くして製品をくっきり）と同じ描き方
   製品の位置は、以前の IS-Net・U2NetP ではなく、CC BY・CC0 の写真だけで学習した segment.py の部品で求める（IS-Net の学習データは、商用利用の条件を確認出来ない為）"""
import numpy as np,cv2
UP=3; V=('contour_line','bbox_overlay','contour_dim_bg','dim_bg_noline','optical_halo')
def clean(p,th=.5):
    """位置の地図（288px、0〜1）→ 穴を埋めた外周の形（3倍の大きさ）"""
    n=p.shape[0]*UP; f=(cv2.resize(p.astype(np.float32),(n,n),interpolation=cv2.INTER_CUBIC)>th).astype(np.uint8)*255; e=lambda k:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)); f=cv2.morphologyEx(cv2.morphologyEx(f,cv2.MORPH_CLOSE,e(9)),cv2.MORPH_OPEN,e(5)); c,_=cv2.findContours(f,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); o=np.zeros_like(f)
    if c: a=max(cv2.contourArea(x) for x in c); [cv2.drawContours(o,[x],-1,255,cv2.FILLED) for x in c if cv2.contourArea(x)>=a*.12]
    if (o>127).mean()<.01: o[:]=255
    return o
def studio(a):
    """棚の写真（背景が純白）の外周"""
    w=(a.min(2)>=252).astype(np.uint8); _,l=cv2.connectedComponents(w,connectivity=4); e=set(np.concatenate([l[0],l[-1],l[:,0],l[:,-1]]).tolist())-{0}; return clean((~(np.isin(l,list(e))&(w>0))).astype(np.float32))
def draw(a,mask,v):
    n=a.shape[0]*UP; rgb=cv2.resize(a,(n,n),interpolation=cv2.INTER_CUBIC); r=max(2,round(n*.005)); d=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)); c,_=cv2.findContours(d,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); lw=max(3,round(n*.006)); F=np.float32
    if v=='contour_line': o=rgb.copy(); cv2.drawContours(o,c,-1,(235,35,55),lw,cv2.LINE_AA)
    elif v=='bbox_overlay':
        o=rgb.copy(); ys,xs=np.where(mask>127); x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max(); px,py=int((x1-x0)*.04),int((y1-y0)*.04); cv2.rectangle(o,(int(max(0,x0-px)),int(max(0,y0-py))),(int(min(n-1,x1+px)),int(min(n-1,y1+py))),(235,35,55),lw,cv2.LINE_AA)
    elif v in('contour_dim_bg','dim_bg_noline'):
        b=cv2.GaussianBlur(rgb,(0,0),max(2.5,n*.006)); g=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)[...,None]; b=(.55*b.astype(F)+.45*g)*.52; s=cv2.GaussianBlur(d.astype(F)/255,(5,5),0)[...,None]; o=np.clip(rgb*s+b*(1-s),0,255).astype(np.uint8)
        if v=='contour_dim_bg': cv2.drawContours(o,c,-1,(245,65,75),max(2,lw-1),cv2.LINE_AA)
    else:
        u=cv2.GaussianBlur(d.astype(F)/255,(0,0),max(5.,n*.015)); h=np.clip(u-d.astype(F)/255,0,1)[...,None]; x=rgb.astype(F); s=np.clip(x+.55*(x-cv2.GaussianBlur(x,(0,0),1.6)),0,255); f=(mask.astype(F)/255)[...,None]; o=np.clip(s*f+x*(1-.55*h)*(1-f),0,255).astype(np.uint8)
    return cv2.resize(o,a.shape[1::-1],interpolation=cv2.INTER_AREA)
