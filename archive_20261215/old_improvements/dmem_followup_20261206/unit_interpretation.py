"""Read-only interpretation of frozen unit-occurrence metrics; no rescoring or human claims."""
import collections
from .common import *

def execute(ctx):
    evaluation=latest(ctx.run,'evaluate');records=[];summary=collections.defaultdict(collections.Counter)
    for entry in rows(evaluation/'case_manifest.jsonl'):
        c=read(Path(entry['path']))
        if not c['method'].endswith('_500') or c['source']!='controlled':continue
        for p in c['predictions']:
            if not p.get('unit'):continue
            d=p['unit'];t=d['predicted'];different=[u for u in t if u!=d['expected']];duplicates=max(t.count(d['expected'])-1,0)
            label='missing_literal_unit' if not t else 'different_literal_unit' if not d['correct'] else 'correct_expected_plus_different_type' if different else 'redundant_same_unit_wording' if duplicates else 'literal_unit_present_once'
            records.append(dict(root_id=c['root_id'],condition=c['condition'],model=c['method'],row_id=p['row']['row_id'],reference=p['row']['ref'],hyp=p['hyp'],expected=d['expected'],normalized_predicted=t,frozen_error_label=d['error_type'],interpretation=label,extra_different_types=different,redundant_same_unit_occurrences=duplicates,semantic=p['evidence']['semantic'],human_status='PENDING_HUMAN_REVIEW'))
            s=summary[(c['condition'],c['method'])];s[label]+=1;s['different_type_occurrences']+=len(different);s['redundant_same_unit_occurrences']+=duplicates;s['frozen_extra_unit_occurrences']+=len(d['extra'])
    keys=['missing_literal_unit','different_literal_unit','correct_expected_plus_different_type','redundant_same_unit_wording','literal_unit_present_once','different_type_occurrences','redundant_same_unit_occurrences','frozen_extra_unit_occurrences']
    jsonl(ctx.out/'unit_occurrence_interpretation.jsonl',records);csvwrite(ctx.out/'summary.csv',[dict(condition=k[0],method=k[1],**{key:v[key] for key in keys}) for k,v in summary.items()]);write(ctx.out/'scope.json',dict(input_evaluation=str(evaluation),frozen_scores_changed=False,human_labels=False,note='An extra normalized occurrence of the same unit can be redundant wording rather than an additional false fact. Literal unit anomalies and complete semantic judgments stay separate.'))
    return dict(cases=len(records),frozen_scores_changed=False)
