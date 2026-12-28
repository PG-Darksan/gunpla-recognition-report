"""公開されている学習済みの重みを timm のモデルに読み込む"""
import os
import importlib, re, torch, timm, h5py, pickle, types, numpy as np
from safetensors.torch import load_file
W=os.path.join(os.environ.get('FT_WORK','.'),'dl_weights','')
IN=((0.485,0.456,0.406),(0.229,0.224,0.225)); H=((.5,.5,.5),(.5,.5,.5))
ZOO={ # name: (timm arch, file, norm, 表示名, 事前学習)
 'siglip2_b16':('vit_base_patch16_siglip_224','siglip2_b16_224.npz',H),
 'siglip_b16':('vit_base_patch16_siglip_224','siglip_b16_224.npz',H),
 'siglip2_b16_384':('vit_base_patch16_siglip_384','siglip2_b16_384.npz',H),
 'siglip_b16_384':('vit_base_patch16_siglip_384','siglip_b16_384.npz',H),
 'vit_b16':('vit_base_patch16_224','vit_b16_in21k.npz',H),
 'vit_s16':('vit_small_patch16_224','vit_s16_in21k.npz',H),
 'swin_t':('swin_tiny_patch4_window7_224','swin_t_22k.pth',IN),
 'convnext_t':('convnext_tiny','convnext_t_top.h5',IN),
 'effnetv2_s':('tf_efficientnetv2_s','effnetv2_s_21k.pth',H),
 'resnet50':('resnet50','resnet50_a1.pth',IN),
 'dinov2_b14':('vit_base_patch14_dinov2','dinov2_b14.pth',IN),
 'dinov2_s14':('vit_small_patch14_dinov2','dinov2_s14.pth',IN),
 'convnext_t22k':('convnext_tiny','convnext_t_22k.pth',IN),
 # CNN の大きい版（timm の Hugging Face の頁の model.safetensors。どれも Apache-2.0。same100/cnn.py で使う）
 'convnext_b':('convnext_base','convnext_b_22k.safetensors',IN),
 'convnext_l':('convnext_large','convnext_l_22k.safetensors',IN),
 'effnetv2_m':('tf_efficientnetv2_m','effnetv2_m_21k.safetensors',H),
 'dinov3_b16':('vit_base_patch16_dinov3','dinov3_b16.safetensors',IN),
 'dinov3_l16':('vit_large_patch16_dinov3','dinov3_l16.safetensors',IN), 'dinov3_h16p':('vit_huge_plus_patch16_dinov3','dinov3_h16p.safetensors',IN),  # timm 配布の重み。L＝3.0億個、H+＝8.4億個
 'clip_b16':('vit_base_patch16_clip_224','clip_b16.safetensors',((0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))),
 # 大型（11.6億・11.4億・6.3億・3.0億）
 'siglip2_g16':('vit_giantopt_patch16_siglip_256','siglip2_gopt16_256.safetensors',H),
 'dinov2_l14r':('vit_large_patch14_reg4_dinov2','dinov2_l14r.safetensors',IN),  # 3.0億個。register 付きの版（部品の照合で試した）
 'dinov2_g14':('vit_giant_patch14_dinov2','dinov2_g14.safetensors',IN),
 'vit_h14':('vit_huge_patch14_224','vit_h14_in21k.safetensors',H),
 'vit_l16':('vit_large_patch16_224','vit_l16_in21k.safetensors',H),
 'vit_b16_orig':('vit_base_patch16_224','vit_b16_orig_in21k.safetensors',H),  # ViT-H/14 と同じ初期の学習法の版。大きさ以外の差を見る対照
 'mobilenetv3_l':('mobilenetv3_large_100','mobilenetv3_l.pth',IN),
}
def safe_load(p):
    if p.endswith('.safetensors'): return load_file(p)
    try: return torch.load(p,map_location='cpu',weights_only=True)
    except pickle.UnpicklingError: pass
    class U(pickle.Unpickler):  # 旧形式用。テンソル復元に必要な型だけを許可
        OK={('collections','OrderedDict'),('torch._utils','_rebuild_tensor_v2'),('torch._utils','_rebuild_parameter')}|{('torch',t+'Storage') for t in ('Float','Long','Half','Int')}
        def find_class(self,m,n):
            if (m,n) not in self.OK: raise pickle.UnpicklingError(f'blocked {m}.{n}')
            return super().find_class(m,n)
    mod=types.ModuleType('safe_pickle'); mod.Unpickler=U; mod.load=lambda f,**k:U(f,**k).load(); mod.UnpicklingError=pickle.UnpicklingError
    return torch.load(p,map_location='cpu',weights_only=False,pickle_module=mod)
def keras_convnext(path):
    f=h5py.File(path,'r'); g=f['model_weights'] if 'model_weights' in f else f; D={}
    def v(n,o):
        if isinstance(o,h5py.Dataset): D[n]=np.array(o)
    g.visititems(v); sd={}
    def pick(*keys):
        r=[k for k in D if all(x in k for x in keys)]; assert len(r)==1,(keys,r[:4]); return torch.tensor(D[r[0]])
    conv=lambda k:k.permute(3,2,0,1)
    names=sorted(D); P='convnext_tiny_'
    sd['stem.0.weight']=conv(pick(P+'stem','conv','kernel')); sd['stem.0.bias']=pick(P+'stem','conv','bias')
    sd['stem.1.weight']=pick(P+'stem','layernorm','gamma'); sd['stem.1.bias']=pick(P+'stem','layernorm','beta')
    for i,n in enumerate((3,3,9,3)):
        if i:
            q=P+f'downsampling_block_{i-1}'; t=f'stages.{i}.downsample.'
            sd[t+'0.weight']=pick(q,'gamma'); sd[t+'0.bias']=pick(q,'beta'); sd[t+'1.weight']=conv(pick(q,'kernel')); sd[t+'1.bias']=pick(q,'bias')
        for b in range(n):
            q=P+f'stage_{i}_block_{b}_'; t=f'stages.{i}.blocks.{b}.'
            sd[t+'gamma']=pick(q+'layer_scale')
            dw=pick(q+'depthwise_conv','kernel'); sd[t+'conv_dw.weight']=dw.permute(3,2,0,1) if dw.shape[2]==1 else dw.permute(2,3,0,1)
            sd[t+'conv_dw.bias']=pick(q+'depthwise_conv','bias'); sd[t+'norm.weight']=pick(q+'layernorm','gamma'); sd[t+'norm.bias']=pick(q+'layernorm','beta')
            for a,c in (('pointwise_conv_1','fc1'),('pointwise_conv_2','fc2')):
                sd[t+f'mlp.{c}.weight']=pick(q+a,'kernel').T; sd[t+f'mlp.{c}.bias']=pick(q+a,'bias')
    sd['head.norm.weight']=pick(P+'head_layernorm','gamma'); sd['head.norm.bias']=pick(P+'head_layernorm','beta')
    sd['head.fc.weight']=pick(P+'head_dense','kernel').T; sd['head.fc.bias']=pick(P+'head_dense','bias')
    return sd
def build(name,num_classes=0,img_size=None,**kw):
    arch,file,norm=ZOO[name]; 
    if not os.path.exists(W+file) and os.path.exists(W+os.path.splitext(file)[0]+'.safetensors'): file=os.path.splitext(file)[0]+'.safetensors'  # Hugging Face の timm の頁から取った時
    if name=='convnext_t':
        m=timm.create_model(arch,pretrained=False,**kw); m.load_state_dict(keras_convnext(W+file),strict=True)
        if num_classes==0: m.reset_classifier(0)
        return m,norm
    if 'dinov2' in arch or name=='siglip2_g16': kw.update(img_size=img_size or 224)
    elif img_size and 'vit' in arch: kw.update(img_size=img_size)
    m=timm.create_model(arch,pretrained=False,num_classes=0,**kw)
    if file.endswith('.npz'): m.load_pretrained(W+file)
    else:
        sd=safe_load(W+file); sd=sd.get('model',sd)
        if name.startswith(('dinov','clip','convnext')) or (file.endswith('.safetensors') and not name.startswith('effnet')):  # 公式の形式を timm の形に直す
            mod={'dinov2':'vision_transformer','clip':'vision_transformer','convnext':'convnext','dinov3':'eva'}.get((re.match('dinov2|dinov3|clip|convnext',name) or ['dinov2'])[0])
            sd=importlib.import_module('timm.models.'+mod).checkpoint_filter_fn(sd,m)
        if name=='swin_t':
            from timm.models.swin_transformer import checkpoint_filter_fn; sd=checkpoint_filter_fn(sd,m)
        r=m.load_state_dict(sd,strict=False); bad=[k for k in r.missing_keys if 'relative_position_index' not in k and 'attn_mask' not in k]
        assert not bad,(name,bad[:5],len(bad))
    return m,norm
