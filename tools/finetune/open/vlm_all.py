"""生成AIに、公開モデルと同じ条件で100問＋未知20問を解かせる：100製品全ての写真（各3枚）から選ばせ、写真以外は何も渡さない
   FT_WORK の中で実行する（legacy/ は 7_export_eval.py の出力）。Claude Code の CLI（claude -p）を使う
   vlm_all.py check <モデル>            写真300枚が全部届いているかを、カタログの写真だけで確かめる（本番の写真は使わない）
   vlm_all.py run <モデル> <名前> [乱数]　 → vlm_all/<名前>.jsonl（1問1行。途中から続けられる）。採点はしない
   vlm_all.py score <名前> …            採点
   渡さない物：製品名、ファイル名、製品の元の番号、画像検索の結果。道具（ファイルの閲覧、検索等）も使わせない
   番号は並び毎に混ぜ直す（元の並びは同じ機体が続くので、そのままだと手がかりになる）。1問毎に、カタログを見せた直後の状態から別々に始めるので、他の問の写真や答えは見えない"""
import sys,os,json,base64,re,subprocess,threading,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
K=[f'K{i:03d}' for i in range(1,101)]; U=[f'U{i:03d}' for i in range(1,21)]; ORDERS=4; EFFORT=os.environ.get('EFFORT','high'); BOX=os.path.abspath('vlm_all/box')
SYSTEM='あなたは、写真を見比べて同じ製品を探す係です。渡された写真だけを見て答えて下さい。'
INTRO='プラモデルのカタログです。製品は100個で、1製品につき写真が3枚有ります。写真の前に書いた数字が製品番号です。'
READY='カタログは以上です。次に、問題の写真を1枚渡します。今は OK とだけ答えて下さい。'
ASK='''この写真の製品は、カタログのどの製品ですか。カタログの100製品全てと見比べて選んで下さい。
- top3: 近い順に、製品番号を3つ。1つ目が答え。カタログに無いと思う場合も、必ず一番近い物から3つ書く
- in_catalog: 同じ製品（同じ機体で、同じグレード・同じ版）がカタログに有れば true、無ければ false
- confidence: 答えの製品と同じ製品だと思う度合い。0.00〜1.00
最後の行に、次の形の JSON だけを書いて下さい。
{"top3": [番号, 番号, 番号], "in_catalog": true か false, "confidence": 数値}'''
txt=lambda s:dict(type='text',text=s)
def img(p): return dict(type='image',source=dict(type='base64',media_type='image/webp',data=base64.b64encode(open(f'legacy/images/{p}.webp','rb').read()).decode()))
def call(model,content,resume=None):
    os.makedirs(BOX,exist_ok=True); c=['claude','-p','--model',model,'--effort',EFFORT,'--input-format','stream-json','--output-format','stream-json','--verbose','--tools','','--system-prompt',SYSTEM,'--strict-mcp-config','--setting-sources','','--disable-slash-commands']+(['--resume',resume,'--fork-session'] if resume else [])
    t=time.time(); r=subprocess.run(c,input=json.dumps(dict(type='user',message=dict(role='user',content=content)))+'\n',capture_output=True,text=True,timeout=1800,cwd=BOX)
    ev=[json.loads(l) for l in r.stdout.splitlines() if l.startswith('{')]; R=[e for e in ev if e.get('type')=='result']
    if not R or R[0].get('is_error'): raise RuntimeError((R[0].get('result') if R else r.stderr[-500:]) or '応答無し')
    A=[e['message'] for e in ev if e.get('type')=='assistant']; return dict(sid=R[0]['session_id'],text=R[0]['result'],sec=round(time.time()-t,1),usage=R[0]['usage'],usd=R[0]['total_cost_usd'],served=sorted({a['model'] for a in A}),limit=[e['rate_limit_info'].get('unifiedWindows',{}).get('five_hour',{}).get('utilization') for e in ev if e.get('type')=='rate_limit_event'][-1:])
def catalog(order): return [txt(INTRO)]+[x for n,k in enumerate(order,1) for x in [txt(f'製品 {n}')]+[img(f'catalog_v{v}/{k}') for v in (1,2,3)]]
def parse(s): d=json.loads(re.findall(r'\{[^{}]*\}',s)[-1]); t=[int(v) for v in d['top3']]; assert len(set(t))==3 and all(1<=v<=100 for v in t) and isinstance(d['in_catalog'],bool); return t,d['in_catalog'],float(d['confidence'])
def orders(seed): g=np.random.default_rng(seed); O=[[K[i] for i in g.permutation(100)] for _ in range(ORDERS)]; Q=[(('eval/' if q[0]=='K' else 'unknown/')+q) for q in K+U]; return O,[(Q[i],j%ORDERS) for j,i in enumerate(g.permutation(len(Q)))]
def run(model,name,seed):
    O,Q=orders(seed); f=f'vlm_all/{name}.jsonl'; os.makedirs('vlm_all',exist_ok=True); done={json.loads(l)['q'] for l in open(f)} if os.path.exists(f) else set(); out=open(f,'a')
    lock=threading.Lock()
    def one(o,sid,q):
        for a in range(4):
            try:
                r=call(model,[txt('問題の写真'),img(q),txt(ASK)],sid); t,i,c=parse(r['text']); d=dict(q=q,order=o,top3=[O[o][v-1] for v in t],num=t,in_catalog=i,confidence=c,tries=a+1,**{k:r[k] for k in ('text','sec','usage','usd','served','limit')})
                with lock: out.write(json.dumps(d,ensure_ascii=False)+'\n'); out.flush()
                return
            except Exception as e: print(q,'やり直し',repr(e)[:300],flush=True); time.sleep(10*(a+1))
    def part(o):  # 並び1つ分：カタログを1回見せ、その状態から1問ずつ別々に分かれて解く
        todo=[q for q,x in Q if x==o and q not in done]
        if not todo: return
        b=call(model,catalog(O[o])+[txt(READY)])
        with ThreadPoolExecutor(int(os.environ.get('PAR','4'))) as P: list(P.map(lambda q:one(o,b['sid'],q),todo))
    with ThreadPoolExecutor(ORDERS) as P: list(P.map(part,range(ORDERS)))
    print(name,'済',sum(1 for _ in open(f)),'/ 120',flush=True)
def check(model):
    O,_=orders(1); b=call(model,catalog(O[0])+[txt(READY)]); print(b['usage'],b['served'],b['usd'])
    for n in (1,2,34,67,100):  # 棚の写真そのものを見せて、番号が返るか
        r=call(model,[txt('問題の写真'),img(f'catalog_v2/{O[0][n-1]}'),txt(ASK)],b['sid']); print(n,'→',r['text'][-120:].replace('\n',' '),r['sec'],'秒',{k:v for k,v in r['usage'].items() if k.endswith('tokens')},r['served'],r['limit'],flush=True)
def score(names):
    T={k['id']:k['eval_tier'][:2] for k in json.load(open('legacy/meta.json'))['kits']}
    for n in names:
        R={r['q'].split('/')[1]:r for r in map(json.loads,open(f'vlm_all/{n}.jsonl'))}; assert len(R)==120,(n,len(R)); hit=np.array([R[k]['top3'][0]==k for k in K]); t=np.array([T[k] for k in K]); g=np.random.default_rng(0); TI=('T1','T2','T3','T4')
        ci=np.percentile(np.mean([hit[t==x][g.integers(0,(t==x).sum(),(4000,(t==x).sum()))].mean(1) for x in TI],0)*100,[2.5,97.5]); c=lambda S:np.array([R[q]['confidence'] for q in S]); a,b=c(K)[:,None],c(U)
        print(n,'1位',int(hit.sum()),'%',ci.round(1),{x:float(hit[t==x].mean()*100) for x in TI},'3位以内',sum(k in R[k]['top3'] for k in K),'未知AUC',round(float((a>b).mean()+.5*(a==b).mean()),3),'断れた未知',sum(not R[u]['in_catalog'] for u in U),'/20 既知を断った',sum(not R[k]['in_catalog'] for k in K),'断った後の既知の正答',sum(R[k]['in_catalog'] and R[k]['top3'][0]==k for k in K),'応答したモデル',{s for r in R.values() for s in r['served']},'平均秒',round(np.mean([r['sec'] for r in R.values()]),1),'やり直し',sum(r['tries']-1 for r in R.values()))
        print('  間違い',[(k,T[k],R[k]['top3']) for k in K if R[k]['top3'][0]!=k])
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='check': check(a[1])
    elif a[0]=='run': run(a[1],a[2],int(a[3]) if len(a)>3 else 1)
    else: score(a[1:])
