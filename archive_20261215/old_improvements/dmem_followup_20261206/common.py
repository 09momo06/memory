import json,hashlib,time
from pathlib import Path
from .frozen.common import read,write,rows,jsonl,sha,latest,Tee,csvwrite,table,digest,GROUPS
from .frozen.frozen_diagnosis.frozen_previous.util import tensor_sha,norm,finite_grad
from .frozen.frozen_diagnosis.frozen_previous.frozen_diag.legacy.models import build
from .frozen.frozen_diagnosis.frozen_previous.frozen_diag.legacy.transforms import Transform
from .frozen.frozen_diagnosis.frozen_previous.frozen_diag.legacy.codecs import pack,unpack,mask,CHAIN
from .frozen.frozen_diagnosis.frozen_previous.frozen_diag.legacy.data import Corpus
from .frozen.frozen_diagnosis.frozen_previous.bridge import Bridge
from .frozen.frozen_diagnosis.semantics import aggregate,assess,atoms,normalize,parse,DATE,norm_date
ORIGINAL=Path('/home/lj/wtr/dmem/runs/a2_instance_diversity/20261201_114252')
HISTORY=Path('/home/lj/wtr/dmem/runs/dmem_v3/20261127_151738_v3')
DIAGNOSTIC=Path('/home/lj/wtr/dmem/runs/a2_failure_diagnosis/20261201_103212')
FAMILIES=['payment','negated_visit','identifier','rice_transfer','date_revision','debt']
FAMILY_COUNTS={'payment':13,'negated_visit':1,'identifier':16,'rice_transfer':13,'date_revision':8,'debt':13}
SEED=26120631
METHODS=['SONAR_full','PCA_zero','old512_500','new4096_500','old512_250','new4096_250']
def factkey(f):return digest(normalize(f))
def inventory(ctx):return read(latest(ctx.run,'inventory')/'inventory.json')
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)
def stamp():
    from datetime import datetime,timezone,timedelta
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def csvwrite(path,records):
    """Analysis tables can legitimately have source-specific or zero-count columns."""
    import csv
    records=list(records);fields=list(dict.fromkeys(k for row in records for k in row))
    with open(path,'x',newline='',encoding='utf-8') as f:
        if fields:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
def protected(ctx):
    d=read(latest(ctx.run,'inventory')/'protected_inputs.json');result={p:sha(Path(p))==h for p,h in d.items()};assert all(result.values());return result
