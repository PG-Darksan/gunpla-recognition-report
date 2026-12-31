"""練習問題だけで、どれを組むかを決める → choice.json。その後 `4_pick.py final` で、本番の100問を1回だけ採点する
   決め方（本番を解く前に固定）：重みの有るモデル（5つなら31通り、ViT-H/14 と ViT-g/14 を足した7つなら127通り）の組の中で、練習問題の正解率（T1〜T4の平均）が一番高い物。同点なら、1位と2位の点差の平均が大きい物"""
import json,os,sys,itertools,numpy as np
sys.path[:0]=[os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'open')]
import match
FIVE=['l_vit_l16','l_vit_b16','l_siglip2_b16','l_siglip2_g16','l_dinov2_b14']; ALL=FIVE+[n for n in('l_vit_h14','l_dinov2_g14') if os.path.exists(f'match/prox_{n}.npy')]; TI=('T1','T2','T3','T4')
def data(st): P=json.load(open(st+'.json')); return np.array([x[1] for x in P['Q']]),np.array([x[2] for x in P['Q']])
def acc(s,q,T): ok=s.argmax(1)==q; return ok,[float(ok[T==t].mean()*100) for t in TI]
def ci(ok,T): g=np.random.default_rng(0); b=[ok[T==t][g.integers(0,(T==t).sum(),(4000,(T==t).sum()))].mean(1) for t in TI]; return [round(float(v),1) for v in np.percentile(np.mean(b,0)*100,[2.5,97.5])]
def row(n,s,q,T): ok,t=acc(s,q,T); print(f'{n:44s} {np.mean(t):5.1f}% {ci(ok,T)} {[round(v,1) for v in t]} 正解 {int(ok.sum())}/{len(ok)}',flush=True); return dict(name=n,top1=float(np.mean(t)),ci=ci(ok,T),tiers=t,ok=[int(v) for v in ok])
if len(sys.argv)<2:
    q,T=data('prox'); out=[]
    for n in range(1,len(ALL)+1):
        for c in itertools.combinations(ALL,n): s=match.total('prox',c); so=np.sort(s,1); out.append((np.mean(acc(s,q,T)[1]),float((so[:,-1]-so[:,-2]).mean()),c))
    out.sort(reverse=True); rows=[row('+'.join(x[2:] for x in c),match.total('prox',c),q,T) for _,_,c in out[:8]]
    print('--- 1モデルずつと、5つの組'); rows+=[row(c[2:],match.total('prox',[c]),q,T) for c in ALL]+[row('5つの組',match.total('prox',FIVE),q,T)]+([row(f'{len(ALL)}つの組',match.total('prox',ALL),q,T)] if ALL!=FIVE else [])
    json.dump(dict(best=out[0][2],all=[(float(a),b,c) for a,b,c in out],rows=rows),open('choice.json','w'),ensure_ascii=False)
else:
    assert not os.path.exists('final.json'),'本番は1回だけ解く'; B=json.load(open('choice.json'))['best']; q,T=data('legacy100'); k=T!='U'; q,T=q[k],T[k]
    R=[row('練習問題で選んだ組 '+'+'.join(x[2:] for x in B),match.total('legacy100',B)[k],q,T)]+[row('5つの組',match.total('legacy100',FIVE)[k],q,T)]+([row(f'{len(ALL)}つの組',match.total('legacy100',ALL)[k],q,T)] if ALL!=FIVE else [])+[row(c[2:],match.total('legacy100',[c])[k],q,T) for c in ALL]; json.dump(R,open('final.json','w'),ensure_ascii=False)
