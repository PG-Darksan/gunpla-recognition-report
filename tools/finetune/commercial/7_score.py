"""学習した重みで、検証用とテスト用の点の表を作る（採点は 8_table.py）。 7_score.py <モデル> <frozen|plain|edge> → sims/"""
import sys,os,json,time,numpy as np,torch,feats
torch.set_num_threads(4); m,a=sys.argv[1:3]; os.makedirs('sims',exist_ok=True); V=json.load(open('batches/info.json'))['variant'] if a=='edge' else None
for st in('val','test'):
    if os.path.exists(f'sims/{m}_{a}_{st}_m.npy'): continue
    t=time.time(); C0,Q,mp,box=feats.data(st,V); C0=np.load(st+'.npz')['C']; Ce=feats.data(st,V)[0]; mod,norm=feats.zoo.build(m); feats.loadw(mod,None if a=='frozen' else f'runs/{m}_{a}.pt'); g=224//mod.patch_embed.patch_size[0]; q,tq=feats.embed(mod,norm,Q,tok=True); c,tc=feats.embed(mod,norm,Ce,tok=True); cc=torch.nn.functional.normalize(c.view(len(c)//3,3,-1).mean(1),dim=1)
    np.save(f'sims/{m}_{a}_{st}_g.npy',(q@cc.T).numpy()); np.save(f'sims/{m}_{a}_{st}_m.npy',feats.match(tq,tc,feats.wq(mp,box,g),feats.wc(C0,g))); print(m,a,st,round(time.time()-t),'s',flush=True); del mod
