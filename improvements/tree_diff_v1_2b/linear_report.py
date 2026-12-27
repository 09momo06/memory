"""Independent §2 deliverables, also used by the final report."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import RUN,read,write

def table(lines,headers,rows):
    def row(v):
        assert len(v)==len(headers)
        return '| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in v)+' |'
    lines.extend([row(headers),row(['---']*len(headers))])
    lines.extend(row(v) for v in rows)
    lines.append('')

def csv_dump(file,rows):
    with (RUN/file).open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        c.writeheader()
        c.writerows(rows)

def fmt(v):
    return '—' if v is None else f'{v:.4f}'

def passed(v):
    return v['pool_top1_acc']>=.85 and v['centered_slot_cos']>=.82 and v['sonar_rougeL']>=.50

