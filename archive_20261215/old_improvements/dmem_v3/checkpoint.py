import random
import numpy as np
import torch
from .io import sha

def constructor(model,config):
    kind=getattr(model,'kind',None)
    if type(model).__name__=='LearnedNested':kind='B1'
    if type(model).__name__=='JointCodec':kind='B2'
    candidates=[m for m in config.get('methods',[]) if m.startswith(kind or '?')]
    return dict(model_class=type(model).__name__,method_id=candidates[0] if len(candidates)==1 else None,kind=kind,width=config.get('width'),transformer_layers=0 if kind=='A1' else config.get('layers'),mlp_core_nonlinear_layers=2 if kind=='A1' else None,attention_heads=0 if kind=='A1' else 8,ffn_ratio=4,dropout=0.,input_dimension=1024,sentences=64,context=False if kind=='A1' else getattr(model,'context',getattr(getattr(model,'decoder',None),'context',True)),restore_steps=getattr(model,'steps',getattr(getattr(model,'decoder',None),'steps',1)),latent_shape=[32,512] if kind=='B2' else None)

def save(path,model,optimizer,step,config,identity,seconds,extra=None):
    torch.save(dict(schema_version=1,constructor=constructor(model,config),model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=None,step=step,config=config,identity=identity,seconds=seconds,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],numpy_rng=np.random.get_state(),python_rng=random.getstate(),extra=extra),path)

def load(path,model,optimizer,config,identity,device):
    ck=torch.load(path,map_location=device,weights_only=False)
    saved_config={k:v for k,v in ck['config'].items() if k!='resume_checkpoints'}
    requested_config={k:v for k,v in config.items() if k!='resume_checkpoints'}
    if saved_config!=requested_config or ck['identity']!=identity:raise ValueError('Resume config/data/transform identity mismatch')
    if 'constructor' in ck and ck['constructor']!=constructor(model,config):raise ValueError('Resume constructor mismatch')
    report=model.load_state_dict(ck['model'],strict=True)
    optimizer.load_state_dict(ck['optimizer'])
    torch.set_rng_state(ck['torch_rng'].cpu());np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
    if ck['cuda_rng']:torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
    return ck
