"""輪郭強調した写真で、公開モデル5つの組を検証する（match.py と同じ計算。小片の特徴を使い回す）。FT_WORK で、contour.py の後に実行する
   contour_match.py run <問題の名前> [条件,…]   → match_ctr/<問題>_<条件>_<モデル>.npy（問×製品）
   contour_match.py show <問題の名前> [条件,…]  → 採点。条件は raw、q_<種類>（問題だけに処理）、b_<種類>（棚にも処理）、fq_/fb_（raw と点を半々で足す）
   位置（切り出す枠）は、処理した後の写真から求め直す"""
import sys,os,json,time,numpy as np,torch,torch.nn.functional as F
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import match,zoo
torch.set_num_threads(int(os.environ.get('TH','4')))
V=['contour_line','bbox_overlay','contour_dim_bg','dim_bg_noline','optical_halo']; ALL=['raw']+['q_'+v for v in V]+['b_'+v for v in V if v!='bbox_overlay']
M={'vit_l16':'lg_vit_l16r','vit_b16':'lg_vit_b16','siglip2_b16':'lg_siglip2_b16r','dinov2_b14':'lg_dinov2_b14r','siglip2_g16':'lg_siglip2_g16r'}; MS=os.environ.get('MODELS',','.join(M)).split(',')
act,st=sys.argv[1:3]; cond=sys.argv[3].split(',') if len(sys.argv)>3 else ALL; f=lambda c,m:f'match_ctr/{st}_{c}_{m}.npy'
img=lambda k,v:np.load(f'{st}.npz')[k] if v=='raw' else np.load(f'ctr/{st}/{k}_{v}.npy')
if act=='run':
    os.makedirs('match_ctr',exist_ok=True); qs=['raw']*('raw' in cond)+[v for v in V if any(c[2:]==v for c in cond)]
    for v in qs:  # 位置
        if os.path.exists(f'ctr/{st}/box_{v}.npy'): continue
        import locate; dm,locate.norm=locate.load(); h=locate.Head(); h.load_state_dict(torch.load('det_head.pt',weights_only=True)); q=img('Q',v); p=torch.cat([h(locate.tokens(dm,q[i:i+64])).sigmoid() for i in range(0,len(q),64)]).detach().numpy(); np.save(f'ctr/{st}/map_{v}.npy',p); np.save(f'ctr/{st}/box_{v}.npy',locate.boxes(p)); del dm; print('位置',v,flush=True)
    for mn in MS:
        todo=[c for c in cond if not os.path.exists(f(c,mn))]
        if not todo: continue
        t=time.time(); m,norm=zoo.build(mn); w=f'runs/{M[mn]}.pt'; ps=14 if '14' in mn else 16
        m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(w,map_location='cpu',weights_only=True).items()})
        m.eval(); K={}
        for v in {'raw' if c[0]!='b' else c[2:] for c in todo}:
            C=img('C',v); Tc,g=match.tokens(m,norm,C,ps); wc=match.product_c(C,g); wc[wc.sum(1)<5]=True; keep=wc.flatten(); nK=len(C)//3; own=torch.arange(nK).repeat_interleave(3*g*g)[keep]; K[v]=(Tc.reshape(-1,Tc.shape[-1])[keep].bfloat16(),[0]+torch.cumsum(torch.bincount(own,minlength=nK),0).tolist()); del Tc
        for v in dict.fromkeys('raw' if c=='raw' else c[2:] for c in todo):
            box,mp=np.load(f'ctr/{st}/box_{v}.npy'),np.load(f'ctr/{st}/map_{v}.npy'); Tq,g=match.tokens(m,norm,match.crops(img('Q',v),box),ps); wq=match.product_q(mp,box,g); wq[wq.sum(1)<5]=True
            for c in [c for c in todo if (c if c=='raw' else c[2:])==v]:
                X,cut=K['raw' if c[0]!='b' else v]; nK=len(cut)-1; S=np.zeros((len(Tq),nK),np.float32)
                for i in range(len(Tq)):
                    s=(Tq[i][wq[i]].bfloat16()@X.T).float()
                    for j in range(nK): S[i,j]=s[:,cut[j]:cut[j+1]].max(1)[0].mean()
                np.save(f(c,mn),S)
            del Tq; print(st,mn,v,round(time.time()-t),'s',flush=True)
        del m,K
else:
    z=lambda s:(s-s.mean(1,keepdims=True))/s.std(1,keepdims=True); tot=lambda c:sum(z(np.load(f(c,m))) for m in MS)/len(MS); P=json.load(open(st+'.json')); q=np.array([x[1] for x in P['Q']]); T=np.array([x[2] for x in P['Q']]); kn=T!='U'; S={c:tot(c) for c in cond if all(os.path.exists(f(c,m)) for m in MS)}
    if 'raw' in S: S.update({'f'+c:(S['raw']+S[c])/2 for c in list(S) if c!='raw'})
    ok={c:(s.argmax(1)==q)[kn] for c,s in S.items()}; g=q[kn]; r=np.random.default_rng(11); G=[np.where(g==k)[0] for k in np.unique(g)]; B=[np.concatenate([G[i] for i in r.integers(len(G),size=len(G))]) for _ in range(2000)]
    from scipy.stats import binomtest
    for c,o in ok.items():
        d=[(o[b].mean()-ok['raw'][b].mean())*100 for b in B] if 'raw' in ok else [0]; w,l=int((o&~ok['raw']).sum()),int((~o&ok['raw']).sum()); so=np.sort(S[c],1)[:,::-1]
        print(f"{c:20s} {o.mean()*100:5.1f}  T1-4 {'/'.join(f'{o[T[kn]==t].mean()*100:.1f}' if (T==t).any() else '-' for t in('T1','T2','T3','T4'))}  差 {o.mean()*100-ok['raw'].mean()*100:+.1f} [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] 直{w}/壊{l} p={binomtest(w,w+l).pvalue if w+l else 1:.3f}  単独 "+(' '.join(f'{(np.load(f(c,m)).argmax(1)==q)[kn].mean()*100:.1f}' for m in MS) if c[0]!='f' else ''),flush=True)
        if st=='legacy100': print('   間違い',[(P['kits'][q[i]],P['kits'][S[c][i].argmax()]) for i in np.where(kn)[0] if S[c][i].argmax()!=q[i]])
