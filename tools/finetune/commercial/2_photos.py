"""pick.json の写真を取得し、288px の正方形と切り抜きを作る。ABO の360度写真は背景が純白なので、切り抜きの学習済みモデルは使わない → X.npy・M.npy・rows.json"""
import json,io,os,sys,urllib.request,numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor
A='https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/spins/original/'; N=288; cv2.setNumThreads(1)
def mask(a):
    w=(a.min(2)>=254).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(w,connectivity=4); H,W=w.shape; edge=set(np.concatenate([l[0],l[-1],l[:,0],l[:,-1]]).tolist())
    bg=np.isin(l,[i for i in range(1,n) if i in edge or st[i,4]>H*W*.0015]); m=(~bg).astype(np.uint8); return cv2.erode(m,np.ones((3,3),np.uint8))*255
def one(j):
    i,p=j
    for t in range(5):
        try: b=urllib.request.urlopen(A+p,timeout=30).read(); break
        except Exception:
            if t==4: raise
    a=cv2.cvtColor(cv2.imdecode(np.frombuffer(b,np.uint8),1),cv2.COLOR_BGR2RGB); m=mask(a); h,w=a.shape[:2]; k=N*.94/max(h,w); s=(max(1,round(w*k)),max(1,round(h*k))); a=cv2.resize(a,s,interpolation=cv2.INTER_AREA); m=cv2.resize(m,s,interpolation=cv2.INTER_AREA)
    X=np.full((N,N,3),255,np.uint8); M=np.zeros((N,N),np.uint8); y,x=(N-s[1])//2,(N-s[0])//2; X[y:y+s[1],x:x+s[0]]=a; M[y:y+s[1],x:x+s[0]]=m; return i,X,M
if __name__=='__main__':
    R=json.load(open('pick.json')); rows=[dict(kit=k,az=a,role=r,file=p,split=d['split'],fam=d['fam']) for k,d in enumerate(R) for a,r,p in d['views']]; X=np.lib.format.open_memmap('X.npy','w+',np.uint8,(len(rows),N,N,3)); M=np.lib.format.open_memmap('M.npy','w+',np.uint8,(len(rows),N,N))
    with ProcessPoolExecutor(24) as p:
        for i,x,m in p.map(one,[(i,r['file']) for i,r in enumerate(rows)],chunksize=16):
            X[i]=x; M[i]=m
            if i%2000==0: print(i,len(rows),flush=True)
    json.dump(rows,open('rows.json','w')); print('写真',len(rows),'切り抜きの割合',float((M[::50]>127).mean()))
