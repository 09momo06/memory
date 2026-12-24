import torch
from .io import read,write
from .models import build
from .evaluate import benchmark

def execute(ctx):
    test=ctx.prereq('test-matrix');decision=read(test/'matrix_decision.json')
    from pca_model import load_model_pca
    costs={}
    for method,row in decision['validation'].items():
        if method=='H1':model=load_model_pca(str(ctx.root/'ckpt/pca/multi.pt'))
        elif method in ('H0','A0'):model=None
        else:
            ck=torch.load(row['checkpoint'],map_location=ctx.device,weights_only=False)
            model=build(method,ck['config']).to(ctx.device);model.load_state_dict(ck['model'],strict=True);model.eval()
        costs[method]=benchmark(ctx,ctx.out,method,model)
        del model;torch.cuda.empty_cache()
    write(ctx.out/'cost_summary.json',costs)
    return dict(methods=list(costs),endpoint='serialized root to raw SONAR; text decoding separately recorded')
