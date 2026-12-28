"""練習問題 pvar を作る：本番と同じ部品の、切り離した別写真（同じ色）を、本番と同じ3種の写りにして、本番の棚80部品から選ばせる"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pickle,numpy as np
from PIL import Image
from pquiz import query
V=pickle.load(open('views.pkl','rb')); A=pickle.load(open('loose.pkl','rb')); Q=[];y=[];t=[]; P=list(V)
for i,p in enumerate(P):
    for k,s,a,m in V[p]:
        if k!='loose': continue
        kit,n=s.split('#'); f,b,_=A[('hg__' if kit[0]=='h' else 'bf__')+kit,int(n)]; q=4; X0,Y0=max(0,b[0]-q),max(0,b[1]-q); M=m[b[1]-Y0:b[1]-Y0+b[3]-b[1],b[0]-X0:b[0]-X0+b[2]-b[0]]
        for j,T in enumerate(('P-T1','P-T2','P-T3')): Q.append(query(dict(src=f,box=b,mask=M),T,np.random.default_rng(len(Q)*7+j+1))); y.append(i); t.append(T)
np.savez('pvar.npz',C=np.stack([V[p][0][2] for p in P]),Q=np.stack(Q),y=np.array(y),t=np.array(t),kit=np.array([(int(p[1:])-1)//20 for p in P])); print(len(Q),'問',len(set(y)),'部品')
