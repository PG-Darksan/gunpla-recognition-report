"""採点。条件は練習問題（prox）だけで決め、100問（legacy100）は最後に1回だけ解く
   score.py cand <問題の名前> <名前,名前,…>　→ 迷った問（1位と2位の点差が TAU 未満）の候補を <問題>_cand.json へ。100問では、生成AIに見せたのと同じ候補の中で迷った問も <問題>_cand_same.json へ
   score.py show <問題の名前> <名前,名前,…>　→ 検索だけ・生成AIを足した時の正解率"""
import sys,os
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import json,numpy as np,match
TAU=float(os.environ.get('TAU','.2')); W=float(os.environ.get('W','1')); TOP=int(os.environ.get('TOP','4')); act,st,names=sys.argv[1:4]; s=match.total(st,names.split(',')); P=json.load(open(st+'.json')); q=np.array([x[1] for x in P['Q']]); T=np.array([x[2] for x in P['Q']]); kn=np.where(T!='U')[0]; TI=('T1','T2','T3','T4'); LEG=st=='legacy100'
o=np.argsort(-s,1); so=np.sort(s,1); mar=so[:,-1]-so[:,-2]; r=np.random.default_rng(11); rd=lambda f:{d['q']:d for d in map(json.loads,open(f))} if os.path.exists(f) else {}
if LEG: K=P['kits']; key={v['true_id']:v for v in json.load(open('legacy/meta.json'))['keys'].values() if v['kind']=='known'}; same=[[K.index(c) for c in key[k]['candidates_raw']] for k in K]
def close(j,c): v=sorted((s[j][x] for x in c),reverse=True); return len(v)>1 and v[0]-v[1]<TAU
if act=='cand':
    A={str(j):[int(x) for x in r.permutation(o[j][:TOP])] for j in kn if mar[j]<TAU}; json.dump(A,open(st+'_cand.json','w')); print('迷った問',len(A),'/',len(kn))
    if LEG: B={str(j):[int(x) for x in r.permutation(sorted(same[j],key=lambda c:-s[j][c])[:TOP])] for j in kn if close(j,same[j])}; json.dump(B,open(st+'_cand_same.json','w')); print('同じ候補の中で迷った問',len(B))
    sys.exit()
def pick(j,c,D):
    if j not in D: return c[int(np.argmax(s[j][c]))]
    d=D[j]; l=np.array(d['lp']); return d['c'][int(np.argmax(W*(l-np.log(np.exp(l).sum()))+s[j][d['c']]))]
def show(n,ok):
    ok=np.array(ok,float); t=T[kn]; g=np.random.default_rng(0); b=[ok[t==x][g.integers(0,(t==x).sum(),(4000,(t==x).sum()))].mean(1) for x in TI]; m=[float(ok[t==x].mean()*100) for x in TI]; ci=[float(v) for v in np.percentile(np.mean(b,0)*100,[2.5,97.5])]
    print(f"{n:26s} {np.mean(m):5.1f}%（{ci[0]:.0f}〜{ci[1]:.0f}） "+' '.join(f'{a} {b:.1f}' for a,b in zip(TI,m)),flush=True); return dict(name=n,top1=float(np.mean(m)),ci=ci,tiers=m,ok=[int(v) for v in ok])
al=list(range(s.shape[1])); A=rd(st+'_vlm.jsonl'); R=[show('検索だけ',[o[j][0]==q[j] for j in kn])]
if A: R.append(show(f'検索＋生成AI（{len(A)}問だけ）',[pick(j,al,A)==q[j] for j in kn]))
out=dict(rows=R,top=[float(np.mean([np.mean([q[j] in o[j][:k] for j in kn if T[j]==t]) for t in TI])*100) for k in(1,2,3,5)],hard=len(A))
if LEG:
    B=rd(st+'_vlm_same.jsonl'); R.append(show('検索だけ・同じ候補',[pick(j,same[j],{})==j for j in kn])); R.append(show(f'検索＋生成AI・同じ候補（{len(B)}問だけ）',[pick(j,same[j],B)==j for j in kn])) if B else None
    U=np.where(T=='U')[0]; best=sum(np.load(f'match/{st}_{n}.npy') for n in names.split(',')).max(1); auc=lambda v:float((v[kn][:,None]>v[U]).mean()+.5*(v[kn][:,None]==v[U]).mean()); out.update(inn=int(sum(j in same[j] for j in kn)),hard_same=len(B),auc_top=auc(best),auc_margin=auc(mar)); print('候補に正解',out['inn'],'未知の見分け 最高点',round(auc(best),3),'点差',round(auc(mar),3))
json.dump(out,open(st+'_result.json','w'),ensure_ascii=False); print('k位以内(1,2,3,5)',[round(v,1) for v in out['top']])
