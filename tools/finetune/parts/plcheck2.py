"""付け直した対の正しさ（手で付けた正解の4キット）と、採用の線"""
import glob,os,pickle,sys,numpy as np
from labels import L
from plcheck import iou
def pick2(k):
    z=np.load(f'pl/{k}.npz',allow_pickle=True); w=np.load(f'pl2/{k}.npz'); s=w['s']*10-w['sh']*2.5; r=np.log(z['sb'][None]/z['sa'][:,None]); 
    for _ in range(2):
        b=s.argmax(1); a=s.argmax(0); mu=[(i,b[i]) for i in range(len(b)) if a[b[i]]==i]; v=sorted(mu,key=lambda x:-s[x])[:max(8,len(mu)//2)]; c=np.median([r[x] for x in v]); s=s-np.clip((np.abs(r-c)-.12)*6,0,3)
    b=s.argmax(1); a=s.argmax(0); B=z['B']; R=[]
    for i in range(len(b)):
        j=b[i]
        if a[j]!=i: continue
        # 重なった候補どうしは同じ部品なので、2位との差から除く
        q=[x for x in np.argsort(-s[i])[:12] if x!=j and not(B[x][0]==B[j][0] and iou(B[x][1],B[j][1])>.25)]; R.append((i,j,s[i,j],s[i,j]-(s[i,q[0]] if q else -9),r[i,j]-c))
    return z,R
if __name__=='__main__':
    P=pickle.load(open('pairs.pkl','rb')); R=[]
    for k,((dx,dy),m) in L.items():
        z,pk=pick2(k); A,B=z['A'],z['B']; rs=sorted(glob.glob(f'parts_raw/{k}__*_r0*.jpg'))
        for p in P:
            if p['kit']!=k or (k,p['id']) in {('hg__h232',31),('hg__h232',40),('hg__h232',75)}: continue
            x0,y0,x1,y1=m[p['id']]; c=x0//dx+2*(y0//dy); rf=os.path.basename(rs[c]); rb=(x0-(c%2)*dx,y0-(c//2)*dy,x1-(c%2)*dx,y1-(c//2)*dy); i=[j for j,a in enumerate(A) if a[0]==os.path.basename(p['src']) and iou(a[1],p['box'])>.6]; h=[j for j,b in enumerate(B) if b[0]==rf and iou(b[1],rb)>.3]
            for a,b,s,mg,rr in pk:
                if i and a==i[0]: R.append((b in h,s,mg,bool(h)))
    R=np.array(R,float); print('採点出来た組',len(R),'内、棚に正解が有る',int(R[:,3].sum()))
    for th in (-9,3.5,4.5,5.5,6.5):
        for mg in (0,.2,.5): g=(R[:,1]>=th)&(R[:,2]>=mg); print(f'点≥{th} 差≥{mg}: {g.sum()}組 正しい {R[g,0].mean()*100:.0f}%',end='  ')
        print()
    print('点の分布',np.percentile(R[:,1],[10,30,50,70,90]).round(1))
