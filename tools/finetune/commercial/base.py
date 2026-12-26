"""共通の部品：重み、合成、輪郭強調"""
import os,sys,glob,io
os.environ.setdefault('FT_WORK','.')
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np,cv2,aug,zoo
from PIL import Image
cv2.setNumThreads(1)
zoo.ZOO['vit_l16']=('vit_large_patch16_224','vit_l16_in21k.npz',zoo.H); zoo.ZOO['dinov2_b14']=('vit_base_patch14_dinov2','dinov2_b14.safetensors',zoo.IN)
MODELS=('vit_l16','vit_b16','siglip2_g16','siglip2_b16','dinov2_b14'); NAME=dict(vit_l16='ViT-L/16',vit_b16='ViT-B/16',siglip2_g16='SigLIP 2 g/16',siglip2_b16='SigLIP 2 B/16',dinov2_b14='DINOv2 B/14')
BG={s:sorted(glob.glob(f'bg/{s}/*.jpg')) for s in('train','val','test')}; aug.BG=BG; aug.ROOM=BG  # 背景は CC0 の部屋の写真だけ（Imagenette と COCO は使わない）
def with_mask(f,a,m,rng):
    """aug の合成 f(写真,切り抜き,乱数) を、同じ乱数でもう一度、白い製品と黒い背景で行い、製品の位置の正解も返す"""
    st=rng.bit_generator.state; im=np.asarray(f(a,m,rng)); end=rng.bit_generator.state; rng.bit_generator.state=st; k=(aug.room_bg,aug.background,aug.cast,aug.occlude)
    aug.room_bg=lambda r,s,n:(k[0](r,s,n),Image.new('RGB',(n,n)))[1]; aug.background=lambda r,s,n:(k[1](r,s,n),Image.new('RGB',(n,n)))[1]; aug.cast=lambda g,r,*d:(k[2](g,r,*d),g)[1]; aug.occlude=lambda g,r,lo,hi:(k[3](g,r,lo,hi),g)[1]
    try: w=np.asarray(f(np.full_like(a,255),m,rng)).mean(2)
    finally: aug.room_bg,aug.background,aug.cast,aug.occlude=k; rng.bit_generator.state=end
    return im,(w>90).astype(np.uint8)*255
def tier(a,m,t,rng,split):
    """T1 別の向き（白背景）、T2 大写し、T3 部屋、T4 部屋＋暗い・小さい・隠れ・低画質"""
    if t=='T1': return a
    if t=='T2':
        ys,xs=np.where(m>127); h,w=ys.max()-ys.min(),xs.max()-xs.min(); s=int(max(h,w)*rng.uniform(.42,.6))
        for _ in range(40):
            y=int(rng.integers(ys.min(),max(ys.min()+1,ys.max()-s+1))); x=int(rng.integers(xs.min(),max(xs.min()+1,xs.max()-s+1))); y=min(y,287-s); x=min(x,287-s)
            if (m[y:y+s,x:x+s]>127).mean()>.55: break
        return np.asarray(Image.fromarray(a).resize((288,288),Image.BICUBIC,box=(x,y,x+s,y+s)))
    if t=='T3': return np.asarray(aug.room(a,m,rng,split,.4,.8,10,(.75,1.15),(.8,1.),.0))
    return np.asarray(aug.room(a,m,rng,split,.28,.6,20,(.35,.85),(.5,.9),.35))
