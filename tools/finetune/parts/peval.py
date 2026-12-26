"""部品の採点（練習問題）。未知の見分けは、正解の部品を棚から抜いた時の最高点と、色だけ変えた偽物で測る"""
import sys,numpy as np
z=lambda s:(s-s.mean(1,keepdims=True))/s.std(1,keepdims=True)
def auc(a,b): return float((a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean())
def color(st):
    d=np.load(f'pm/{st}_sil.npz'); q,c=d['lq'],d['lc']; ab=np.sqrt(((q[:,None,1:3]-c[None,:,1:3])**2).sum(2)); L=np.abs(q[:,None,0]-c[None,:,0]); return ab,L
def show(name,s,y,t):
    ok=s.argmax(1)==y; r=(s>s[np.arange(len(y)),y][:,None]).sum(1); l=s.copy(); l[np.arange(len(y)),y]=-1e9; a=auc(s.max(1),l.max(1)); print(f"{name:34s} {ok.mean()*100:5.1f}%  "+' '.join(f'{x[-2:]} {ok[t==x].mean()*100:.1f}' for x in ('P-T1','P-T2','P-T3'))+f"  3位内 {(r<3).mean()*100:.1f} 5位内 {(r<5).mean()*100:.1f}  AUC {a:.3f}",flush=True); return ok
