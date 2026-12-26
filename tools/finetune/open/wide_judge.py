"""広い参照棚での未知の判定：カタログの1位が、カタログに無い製品（参照棚）の1位より似ていれば答え、そうでなければ「カタログに無い」と断る
   点は wide_match.py の「切る」と「指数」を、同じ重みで足す（環境変数 AGG=0 で単純平均）
   wide_judge.py モデル名,…            練習だけで、断る線を決めて成績を出す（150製品から100を選んでカタログ、残り50＋サイトの他の製品を外側に置く。30通りの平均）
   wide_judge.py モデル名,… score      その線で本番を1回解く。解いた日時を real_count_models.txt に残す"""
import json,os,re,sys,time,numpy as np
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
TI=('T1','T2','T3','T4'); auc=lambda a,b:float((a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean())
src=open(os.path.dirname(os.path.abspath(__file__))+'/practice.py').read(); STOP=eval(re.search(r'STOP=(\{.*?\})\n',open(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/3_split.py').read())[1]); ns=dict(re=re,STOP=STOP); exec(src[src.index('def toks'):src.index('m=json.load')],ns); toks=ns['toks']
def fam(x,y): return any(a==b or (min(len(a),len(b))>=3 and re.match('[ァ-ヴー]',a) and (a in b or b in a)) for a in x for b in y)
def score(X,Y):
    """X:問×カタログ×モデル、Y:問×外側×モデル（使わない相手は nan）→ カタログの点、判定の点（カタログの1位 − 外側の1位）"""
    al=np.concatenate([X,Y],1); Z=((al-np.nanmean(al,1,keepdims=True))/np.nanstd(al,1,keepdims=True)).mean(2); c=Z[:,:X.shape[1]]; return c,c.max(1)-np.nan_to_num(Z[:,X.shape[1]:],nan=-1e9).max(1)
class Practice:
    def __init__(s,names):
        I=json.load(open('wide_idx.json')); s.kits=I['kits']; sel=np.array(I['sel']); P=json.load(open('prox.json')); s.y=np.array([q[1] for q in P['Q']])[sel]; s.T=np.array([q[2] for q in P['Q']])[sel]; A=[int(x) for x in os.environ.get('AGG','1,2').split(',')]; S=np.stack([x for n in names for x in np.load(f'match/w_{n}.npz')['S'][A]],-1).astype(np.float64); q,a=len(sel),len(P['kits']); b=S.shape[1]-len(s.kits); s.M,s.W=S[:q,:a],S[:q,b:]; s.ML,s.WL=S[q:,a:b],S[q:,b:]; s.pos=np.array([s.kits.index(k) for k in P['kits']]); s.n=len(P['kits'])
        t={f"{k['cat']}/{k['kit']}":toks(k['name'],k['code']) for k in json.load(open('kits_wide.json'))}; t=[t[k] for k in P['kits']]; s.F=np.array([[i!=j and fam(a,b) for j,b in enumerate(t)] for i,a in enumerate(t)])
    def run(s,seed,known_outside=True):
        """known_outside=False：未知の製品そのものは、参照棚にも載っていない場合"""
        p=np.random.default_rng(seed).permutation(s.n); A,B=np.sort(p[:100]),np.sort(p[100:]); kn=np.isin(s.y,A); Y=s.W.copy(); Y[:,s.pos[A]]=np.nan
        if not known_outside: i=np.where(~kn)[0]; Y[i,s.pos[s.y[i]]]=np.nan
        c,d=score(s.M[:,A],Y); return kn,A[c.argmax(1)]==s.y,d,s.F[:,A].any(1)[s.y]
    def line(s,R):
        c=np.linspace(-8,8,641); return float(c[int(np.argmax([np.mean([np.mean([(h&(d>x))[k&(s.T==t)].mean() for t in TI])+(d<=x)[~k].mean() for k,h,d,_ in R]) for x in c]))])
    def summary(s,R,line):
        o=[[auc(d[k],d[~k]),auc(d[k],d[~k&f]),auc(d[k],d[~k&~f]),np.mean([h[k&(s.T==t)].mean() for t in TI]),np.mean([(h&(d>line))[k&(s.T==t)].mean() for t in TI]),(d<=line)[~k].mean()] for k,h,d,f in R]; return dict(zip(['未知のAUC','同系列がカタログに有る未知','無い未知','正解率','断った後の既知の正答','断れた未知'],np.mean(o,0).round(3).tolist()))
def real(p,line,tag):
    """本番：カタログ100製品の頁を参照棚から除いて解く。点の表と、既知・未知の判定の点を返す"""
    open('real_count_models.txt','a').write(time.strftime('%F %T ')+tag+' 線%.3f\n'%line); L=json.load(open('legacy/meta.json')); own=[p.kits.index('/'.join(re.search(r'reviews/([^/]+)/([^/]+)/',k['page_url']).groups())) for k in L['kits']]; Y=p.WL.copy(); Y[:,own]=np.nan; c,d=score(p.ML,Y); P=json.load(open('legacy100.json')); hit=c[:100].argmax(1)==np.arange(100); tier=np.array([q[2] for q in P['Q'][:100]]); key={v['true_id']:v for v in L['keys'].values() if v['kind']=='known'}; same=np.array([max((P['kits'].index(q) for q in key[a]['candidates_raw']),key=lambda j:c[i,j])==i for i,a in enumerate(P['kits'])]); hard=np.array([u['difficulty']=='HARD_UNK' for u in L['unknowns']]); return hit,same,tier,d[:100],d[100:],hard
if __name__=='__main__':
    names=sys.argv[1].split(','); p=Practice(names); R=[p.run(s) for s in range(30)]; l=p.line(R); print('練習：断る線 %.2f'%l,p.summary(R,l)); print('　　　参照棚にも載っていない未知の場合',p.summary([p.run(s,False) for s in range(30)],l))
    if sys.argv[2:]==['score']:
        hit,same,tier,kn,un,hard=real(p,l,'広い参照棚 '+sys.argv[1]); r=np.random.default_rng(0); b=np.percentile([auc(kn[r.integers(0,100,100)],un[r.integers(0,20,20)]) for _ in range(3000)],[2.5,97.5]); f=lambda o:f'{o.sum()}/100 '+' '.join(f'{t} {int(o[tier==t].sum())}' for t in TI)
        print('本番：100製品全て',f(hit),'｜同じ候補',f(same)); print(f'未知の見分け AUC {auc(kn,un):.3f}（{b[0]:.3f}〜{b[1]:.3f}） 紛らわしい {auc(kn,un[hard]):.3f} 易しい {auc(kn,un[~hard]):.3f}'); print(f'断れた未知 {(un<=l).sum()}/20 断った後の既知の正答 {(hit&(kn>l)).sum()}/100'); json.dump(dict(hit=hit.astype(int).tolist(),same=same.astype(int).tolist(),known=kn.tolist(),unknown=un.tolist(),hard=hard.tolist(),line=l,tier=tier.tolist(),auc=auc(kn,un),ci=b.tolist()),open('real_wide.json','w'))
