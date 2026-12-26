"""部品の照合モデル：DINOv2 の小片（前景だけ）→ 全体1本＋小片毎の短い特徴。点＝全体の似方と、小片同士の一番似た相手の平均（両方向）の和"""
import sys,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
import zoo
class Net(nn.Module):
    def __init__(s,arch='dinov2_b14',size=168,d=192):
        super().__init__(); s.m,norm=zoo.build(arch,img_size=size); s.size=size; s.g=size//14; D=s.m.num_features; s.pc=nn.Linear(D,256,bias=False); s.pt=nn.Linear(D,d,bias=False); s.a=nn.Parameter(torch.tensor([1.,1.])); s.t=nn.Parameter(torch.tensor(2.3)); s.b=nn.Parameter(torch.tensor(-6.)); s.register_buffer('me',torch.tensor(norm[0]).view(1,3,1,1)*255); s.register_buffer('sd',torch.tensor(norm[1]).view(1,3,1,1)*255)
        for l in(s.pc,s.pt): nn.init.orthogonal_(l.weight)
    def encode(s,x,mk,k=None,freeze=0):
        """x: B×3×H×W（0〜255）、mk: B×H×W（0/1）。k：使う小片の数の上限（学習時は無作為に間引く）"""
        w=F.interpolate(mk[:,None].float(),size=(s.g,s.g),mode='area')[:,0].flatten(1); on=F.max_pool2d(w.view(-1,1,s.g,s.g),3,1,1).flatten(1)>.05; n=int(on.sum(1).max()); n=min(n,k) if k else n; sel=(on.float()*2+(torch.rand_like(w) if s.training else w)).topk(n,1).indices
        with torch.set_grad_enabled(torch.is_grad_enabled() and freeze==0):
            h=s.m.norm_pre(s.m._pos_embed(s.m.patch_embed((x-s.me)/s.sd))); p=s.m.num_prefix_tokens; h=torch.cat([h[:,:p],h[:,p:].gather(1,sel[...,None].expand(-1,-1,h.shape[2]))],1)
            for b in s.m.blocks[:freeze]: h=b(h)
        for b in s.m.blocks[freeze:]: h=b(h)
        h=s.m.norm(h); wt=w.gather(1,sel); ok=wt>.3; ok=ok|(ok.sum(1,keepdim=True)<4); t=h[:,p:]; mean=(t*ok[...,None]).sum(1)/ok.sum(1,keepdim=True); return F.normalize(s.pc(h[:,0]+mean).float(),dim=-1),F.normalize(s.pt(t).float(),dim=-1),ok
    def parts(s,q,c):  # それぞれ B×C：全体の似方、小片の似方
        cq,tq,oq=q; cc,tc,oc=c; S=torch.einsum('qid,cjd->qcij',tq,tc); f=S.masked_fill(~oc[None,:,None],-1).amax(3); f=(f*oq[:,None]).sum(2)/oq.sum(1)[:,None]; b=S.masked_fill(~oq[:,None,:,None],-1).amax(2); b=(b*oc[None]).sum(2)/oc.sum(1)[None]; return cq@cc.T,(f+b)/2
    def sim(s,q,c): a,b=s.parts(q,c); return s.a[0]*a+s.a[1]*b
