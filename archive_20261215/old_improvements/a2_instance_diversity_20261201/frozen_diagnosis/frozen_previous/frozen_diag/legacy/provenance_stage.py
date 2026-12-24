from .io import read,write,sha
from .provenance import export

def execute(ctx):
    for stage in ('audit','metrics','vector-pilot','text-pilot','codec-pilot'):ctx.prereq(stage)
    decisions=list((ctx.run/'test-matrix').glob('*/matrix_decision.json'))
    if len(decisions)!=1:raise ValueError('A unique frozen validation decision is required')
    metrics=ctx.prereq('metrics');decision=read(decisions[0])
    result=export(ctx,decision['validation'],metrics,ctx.out)
    write(ctx.out/'provenance_identity.json',dict(matrix_decision_sha256=sha(decisions[0]),metrics_protocol=read(metrics/'frozen_protocol.json')))
    return result
