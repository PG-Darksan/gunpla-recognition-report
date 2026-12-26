"""自動で作った対の正しさを、手で作った正解（練習問題の4キット）で確かめ、採用の線を決める"""
import sys,glob,os,numpy as np,pickle
from PIL import Image
from labels import L
def score(z):
    G=z['glob'];I=z['iou'];la,lb=z['la'],z['lb']; ab=np.sqrt(((la[:,None,1:3]-lb[None,:,1:3])**2).sum(2)); dL=np.abs(la[:,None,0]-lb[None,:,0]); s=(G*6+I*1.2).max(1)+z['cls']*1.0-np.minimum(ab,40)/14-np.minimum(dL,50)/26
    r=np.log((z['sb'][None]/z['sa'][:,None])); return s,r
def pick(z):
    """互いに一番似た組。大きさの比はキットの中でほぼ一定なので、外れた組は落とす"""
    s,r=score(z); 
    for _ in range(2):
        b=s.argmax(1); a=s.argmax(0); mu=[(i,b[i]) for i in range(len(b)) if a[b[i]]==i]; o=np.sort(s,1); m=o[:,-1]-o[:,-2]; v=sorted(mu,key=lambda x:-s[x])[:max(8,len(mu)//2)]; c=np.median([r[x] for x in v]); s=s-np.clip((np.abs(r-c)-.12)*6,0,3)
    b=s.argmax(1); a=s.argmax(0); o=np.sort(s,1); return [(i,b[i],s[i,b[i]],o[i,-1]-o[i,-2],r[i,b[i]]-c) for i in range(len(b)) if a[b[i]]==i],c
def iou(p,q): x=max(0,min(p[2],q[2])-max(p[0],q[0])); y=max(0,min(p[3],q[3])-max(p[1],q[1])); i=x*y; return i/((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-i+1e-6)
if __name__=='__main__':
    P=pickle.load(open('pairs.pkl','rb')); R=[]
    for k,((dx,dy),m) in L.items():
        if not os.path.exists(f'pl/{k}.npz'): continue
        z=np.load(f'pl/{k}.npz',allow_pickle=True); A,B=z['A'],z['B']; rs=sorted(glob.glob(f'parts_raw/{k}__*_r0*.jpg')); T={}
        for p in P:
            if p['kit']!=k: continue
            x0,y0,x1,y1=m[p['id']]; c=x0//dx+2*(y0//dy); ox,oy=(c%2)*dx,(c//2)*dy; T[(os.path.basename(p['src']),tuple(p['box']))]=(os.path.basename(rs[c]),(x0-ox,y0-oy,x1-ox,y1-oy))
        pk,c=pick(z); n=rec=0
        for (sf,sb_),(rf,rb) in T.items():
            i=[j for j,a in enumerate(A) if a[0]==sf and iou(a[1],sb_)>.6]; h=[j for j,b in enumerate(B) if b[0]==rf and iou(b[1],rb)>.4]; rec+=bool(h)
            for j,b,s,mg,rr in pk:
                if i and j==i[0]: R.append((b in h,bool(h),s,mg,rr))
        print(k,'正解の対',len(T),'候補に有る',rec,'互いに一番',len(pk),'大きさの比',round(float(np.exp(c)),2))
    R=np.array(R,float); print('採点出来た組',len(R)); 
    for th in np.percentile(R[:,2],[0,20,40,60]):
        for mg in(0,.15,.3): g=(R[:,2]>=th)&(R[:,3]>=mg); print(f'点≥{th:.2f} 差≥{mg}: {g.sum()}組 正しい {R[g,0].mean()*100:.0f}%')
