import argparse,contextlib,sys,traceback
from .io import Context,Tee
STAGES=('audit','metrics','baselines','vector-pilot','sonar-bridge','text-pilot','codec-pilot','test-matrix','deployment-cost','diagnostics','provenance','finalize')

def main():
    p=argparse.ArgumentParser(description='Isolated DMEM v3 staged experiments; never launches historical orchestration scripts')
    p.add_argument('--stage',required=True,choices=STAGES)
    p.add_argument('--project-root',required=True);p.add_argument('--data-root',required=True);p.add_argument('--run-dir',required=True)
    p.add_argument('--device',required=True,choices=['cpu','cuda:0']);p.add_argument('--config')
    a=p.parse_args();ctx=Context(a)
    with open(ctx.run/'logs'/f'{a.stage}_{ctx.attempt}.log','x') as f,contextlib.redirect_stdout(Tee(sys.stdout,f)),contextlib.redirect_stderr(Tee(sys.stderr,f)):
        try:
            if a.device=='cpu' and a.stage in ('baselines','sonar-bridge','vector-pilot','text-pilot','codec-pilot','test-matrix','deployment-cost','diagnostics'):
                raise ValueError('This stage requires an explicitly confirmed CUDA device; no implicit GPU selection from a CPU invocation')
            if a.stage in ('vector-pilot','text-pilot','codec-pilot'):
                if not a.config:raise ValueError('Training stage requires config')
                from .train import validate
                validate(ctx.config,a.stage)
            if a.stage=='audit':
                from .audit import execute
            elif a.stage=='metrics':
                from .evaluate import metrics_stage as execute
            elif a.stage=='baselines':
                from .evaluate import baselines_stage as execute
            elif a.stage=='sonar-bridge':
                from .sonar_bridge import bridge_stage as execute
            elif a.stage=='test-matrix':
                from .final_test import execute
            elif a.stage=='deployment-cost':
                from .deployment_cost import execute
            elif a.stage=='diagnostics':
                from .diagnostics import execute
            elif a.stage=='provenance':
                from .provenance_stage import execute
            elif a.stage=='finalize':
                from .summarize import execute
            else:
                from .train import execute
            detail=execute(ctx);ctx.finish('PASS',detail)
        except Exception as e:
            traceback.print_exc();ctx.finish('FAIL',str(e));return 1
    return 0
if __name__=='__main__':sys.exit(main())
