"""カタログ（練習150・本番100）と参照棚を、質問の小片と照合する。 wide_match.py 名前=モデル:重み … → match/w_<名前>.npz（まとめ方3通り × 問 × 製品）。採点はしない
   小片毎に、各製品の中で一番似た小片の点を取り、製品の点にまとめる：
     平均　　：単純平均（match.py と同じ）
     切る　　：その小片の10位の製品より 0.06 以上低い点は、そこで打ち切る。隠れた所や背景の小片に引きずられない
     指数　　：その小片の1位の製品との差を指数で縮める。1位に近い製品だけに点が付く"""
import sys,os,time,json,numpy as np,torch
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import match as mt,zoo
def agg(S): t=S.topk(10,1)[0]; return torch.stack([S.mean(0),torch.maximum(S,t[:,-1:]-.06).mean(0),torch.exp((S-t[:,:1])/.05).mean(0)])
if __name__=='__main__':
    W=np.load('wide.npz'); nP=len(json.load(open('wide_idx.json'))['sel']); G=[np.load('prox.npz')['C'],np.load('legacy100.npz')['C'],W['C']]; a,b=len(G[0])//3,(len(G[0])+len(G[1]))//3; box,mp,Q=np.load('wide_box.npy'),np.load('wide_map.npy'),W['Q']
    for spec in sys.argv[1:]:
        n,r=spec.split('='); p=r.split(':'); t0=time.time(); m,norm=zoo.build(p[0]); ps=14 if '14' in p[0] else 16; m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(p[1],map_location='cpu',weights_only=True).items()}); m.eval(); Tq,g=mt.tokens(m,norm,mt.crops(Q,box),ps); wq=mt.product_q(mp,box,g); wq[wq.sum(1)<5]=True; K=[];own=[];N=0
        for C in G:
            for s in range(0,len(C),600): c=C[s:s+600]; f,_=mt.tokens(m,norm,c,ps); wc=mt.product_c(c,g); wc[wc.sum(1)<5]=True; k=wc.flatten(); K.append(f.reshape(-1,f.shape[-1])[k].bfloat16()); own.append((torch.arange(len(c)//3)+N+s//3).repeat_interleave(3*g*g)[k])
            N+=len(C)//3
        K=torch.cat(K).T.contiguous(); own=torch.cat(own); O=np.zeros((3,len(Q),N),np.float32)
        with torch.inference_mode():
            for i in range(len(Q)):  # 練習の問は練習のカタログ、本番の問は本番のカタログだけと比べる
                s=(Tq[i][wq[i]].bfloat16()@K).float(); S=torch.full((len(s),N),-1.).scatter_reduce_(1,own.expand(len(s),-1),s,'amax'); u=torch.cat([torch.arange(a) if i<nP else torch.arange(a,b),torch.arange(b,N)]); O[:,i,u.numpy()]=agg(S[:,u]).numpy()
        np.savez(f'match/w_{n}.npz',S=O); print(n,round(time.time()-t0),'s',flush=True)
