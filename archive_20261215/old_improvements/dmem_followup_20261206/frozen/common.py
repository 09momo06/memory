import json,hashlib
from pathlib import Path
from .frozen_diagnosis.common import read,write,rows,jsonl,sha,latest,Tee,csvwrite,table,digest,GROUPS
from .frozen_diagnosis.frozen_previous.util import tensor_sha,norm,finite_grad
PREPARED=Path('/home/lj/wtr/dmem/runs/a2_failure_diagnosis/20261201_103212/summarize/20261201_105923_da6782/next_round')
def previous(ctx):return ctx.root/'runs/a2_generalization/20261130_110733'
def diagnosis(ctx):return ctx.root/'runs/a2_failure_diagnosis/20261201_103212'
def cohorts(ctx):return read(latest(ctx.run,'prepare')/'evaluation_protocol.json')['cohorts']
