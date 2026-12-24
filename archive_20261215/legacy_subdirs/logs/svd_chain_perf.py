import json,time,gc
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from ops_model import RestorerP
from svd_chain.core import restore_chain,leaf_losses
from svd_chain.data import ChainDataset

torch.set_num_threads(1)
root=Path('results/svd_chain_v1_continue_w500')
cfg=json.loads((root/'config.json').read_text())
cache=Path('data/svd_chain_v1')
manifest=cfg['cache_manifests']['train']
chosen=next(p.parent for p in cache.glob('train_*/manifest.json') if json.loads(p.read_text())['identity']==manifest['identity'])
ds=ChainDataset('data',chosen)
batches={bs:next(iter(DataLoader(ds,batch_size=bs,shuffle=False))) for bs in (4,16)}
ck=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
model=RestorerP(levels=3).cuda();model.load_state_dict(ck['model']);model.train()
opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
results=[]
for name,bs,accum,amp,cp in [('bf16_b16_no_recompute',16,1,True,False),('fp32_b16_no_recompute',16,1,False,False),('bf16_b16_recompute',16,1,True,True)]:
 b={k:v.cuda() for k,v in batches[bs].items()}
 try:
  model.load_state_dict(ck['model']);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
  def step():
   opt.zero_grad(set_to_none=True)
   for _ in range(accum):
    out=restore_chain(model,b['root'],b['basis'],b['projections'],amp=amp,checkpointing=cp)
    l=leaf_losses(out,b['target']).mean()/accum
    if not torch.isfinite(l):raise RuntimeError('nonfinite loss')
    l.backward()
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
   opt.step()
   return float(l),float(norm)
  for _ in range(3):step()
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
  for _ in range(10):loss,norm=step()
  torch.cuda.synchronize();seconds=(time.perf_counter()-start)/10
  row={'config':name,'bs':bs,'accum':accum,'amp':amp,'checkpointing':cp,'seconds_per_update':seconds,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,'loss':loss,'grad_norm':norm,'estimated_29500_update_hours':seconds*29500/3600}
 except torch.cuda.OutOfMemoryError:
  row={'config':name,'oom':True}
 results.append(row);print(json.dumps(row),flush=True)
 del b;gc.collect();torch.cuda.empty_cache()
Path('results/svd_chain_speed_benchmark.json').write_text(json.dumps(results,indent=2)+'\n')
