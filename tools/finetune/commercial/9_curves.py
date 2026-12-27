"""学習曲線の図：runs/*.json → curves.png（学習損失と検証損失、同じ測り方）・batch_loss.png（学習バッチそのものの損失）"""
import json,os,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'IPAPGothic','axes.edgecolor':'#cccccc','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','text.color':'#191919','axes.unicode_minus':False})
M=[('vit_l16','ViT-L/16'),('vit_b16','ViT-B/16'),('siglip2_g16','SigLIP 2 g/16'),('siglip2_b16','SigLIP 2 B/16'),('dinov2_b14','DINOv2 B/14')]; A=[('plain','輪郭強調なし'),('edge','輪郭強調あり')]; R={(m,a):json.load(open(f'runs/{m}_{a}.json')) for m,_ in M for a,_ in A if os.path.exists(f'runs/{m}_{a}.json')}; B,O='#257de0','#f47230'
def frame(ax): [ax.spines[s].set_visible(False) for s in('top','right')]; ax.grid(axis='y',color='#eeeeee',lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0,labelsize=9); ax.set_xlim(-3,156); ax.set_xticks([0,50,100,150])
f,X=plt.subplots(2,5,figsize=(15,6.6),sharex=True,sharey=True)
for j,(m,n) in enumerate(M):
    for i,(a,t) in enumerate(A):
        ax=X[i,j]; frame(ax); r=R.get((m,a))
        if i==0: ax.set_title(n,fontsize=13,loc='left')
        if j==0: ax.set_ylabel(t+'\n損失',fontsize=11)
        if i==1: ax.set_xlabel('学習の歩数',fontsize=10)
        if not r: ax.text(75,4,'学習中',ha='center',color='#666666'); continue
        c=r['check']; s=[x['step'] for x in c]; v=[x['val_loss'] for x in c]; ax.plot(s,[x['train_loss'] for x in c],color=B,lw=2,label='学習損失'); ax.plot(s,v,color=O,lw=2,label='検証損失'); b=s.index(r['best_step']); ax.plot(s[b],v[b],'o',ms=9,color=O,mec='white',mew=2,label='使った重み（検証損失が最小）',ls='none'); ax.annotate(f'{s[b]}歩目 {v[b]:.2f}',(s[b],v[b]),xytext=(0,11),textcoords='offset points',ha='right' if s[b]>75 else 'left',fontsize=10)
        ax.text(153,7.35,('早期停止：'+str(r['stopped_at'])+'歩で打ち切り') if r['early'] and r['stopped_at']<r['cfg']['steps'] else '早期停止は掛からず、上限の150歩',ha='right',fontsize=9,color='#666666')
        if r['stopped_at']<150: ax.axvline(r['stopped_at'],color='#999999',lw=1,ls=(0,(3,3)))
X[0,0].set_ylim(0,8.2); h,l=X[0,0].get_legend_handles_labels(); f.legend(h,l,loc='upper right',ncol=3,frameon=False,fontsize=11,bbox_to_anchor=(.99,1)); f.suptitle('5モデルの学習曲線',x=.01,ha='left',fontsize=16); f.tight_layout(rect=(0,0,1,.95)); f.savefig('curves.png',dpi=170); plt.close(f)
f,X=plt.subplots(1,5,figsize=(15,3.4),sharey=True)
for ax,(m,n) in zip(X,M):
    frame(ax); ax.set_title(n,fontsize=13,loc='left'); ax.set_xlabel('学習の歩数',fontsize=10)
    for (a,t),c in zip(A,(B,O)):
        if (m,a) in R: h=np.array(R[m,a]['loss']); k=np.convolve(h,np.ones(5)/5,'valid'); ax.plot(np.arange(len(k))+2,k,color=c,lw=2,label=t)
X[0].set_ylabel('損失（5歩の平均）',fontsize=11); h,l=X[0].get_legend_handles_labels(); f.legend(h,l,loc='upper right',ncol=2,frameon=False,fontsize=11,bbox_to_anchor=(.99,1.01)); f.suptitle('学習に使った写真そのものの損失',x=.01,ha='left',fontsize=15); f.tight_layout(rect=(0,0,1,.97)); f.savefig('batch_loss.png',dpi=170)
