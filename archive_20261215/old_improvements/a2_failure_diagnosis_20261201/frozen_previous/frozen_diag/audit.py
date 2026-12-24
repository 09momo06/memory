import json,re,collections,difflib,shutil
from pathlib import Path
import numpy as np
from .util import read,write,jsonl,rows,sha
from .legacy.data import Corpus
from .spans import typed_spans,normalize_map,token_offsets,NEG,DATE,UNIT,MOD


def execute(ctx):
    snapshot=ctx.run/'source_snapshot/dmem_v3'
    if not snapshot.exists():
        shutil.copytree(ctx.root/'improvements/dmem_v3',snapshot,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pt','*.pth','*.bin'))
        for name in ('AGENTS.md','entity.py'):shutil.copy2(ctx.root/name,ctx.run/'source_snapshot'/name)
    hist=ctx.history;corpus=Corpus(ctx.data,'train')
    metrics=sorted((hist/'metrics').glob('*/frozen_protocol.json'))[-1].parent
    prepared=sorted((hist/'provenance').glob('*/training_provenance.json'))[-1].parent
    controls=rows(metrics/'controlled_train.jsonl')
    inventories=dict(natural_all_positions=len(corpus.sents),natural_group_eligible_positions=len(corpus.groups)*64,natural_complete_roots=len(corpus.groups),controlled_positions=len(controls),controlled_roots=len(controls)//64)
    jsonl(ctx.out/'natural_group_index.jsonl',(dict(index=i,blocks=g.tolist()) for i,g in enumerate(corpus.groups)))
    summaries={};by_method={};base_plans={}
    for method in ('A1-V','A2-V','A2-T','A3-T','B1-T','B2-T'):
        plans=rows(prepared/f'{method}_training_sample_plan.jsonl');base_plans[method]=plans;unique_ce=set();unique_vec=set();text_hashes=set();ce_counter=collections.Counter();root_counter=collections.Counter();source_updates=collections.Counter();leaf_ce=collections.Counter();sentence_seen=collections.Counter();out=[];draws=0
        for p in plans:
            source=p['source'];ids=p['group_indices'];is_control=source=='controlled_train'
            batch=[]
            for g in ids:
                root_counter[(source,g)]+=1
                indices=list(range(g*64,(g+1)*64)) if is_control else [int(b*16+i) for b in corpus.groups[g] for i in range(16)]
                batch.extend(indices)
            for i in batch:unique_vec.add((source,i));sentence_seen[(source,i)]+=1
            selected=[batch[j] for j in p['text_positions']]
            assert selected==p['sentence_indices']
            newly=0
            for pos,index in zip(p['text_positions'],selected):
                key=(source,index);newly+=key not in unique_ce;unique_ce.add(key);ce_counter[source]+=1;leaf_ce[(source,pos%64//16+1)]+=1;draws+=1
                text=controls[index]['ref'] if is_control else corpus.sents[index]
                text_hashes.add(__import__('hashlib').sha256(text.encode()).hexdigest())
            source_updates[source]+=1
            out.append(dict(update=p['step'],source=source,roots=len(ids),vector_sentences=len(batch),text_CE_sentences=len(selected),text_CE_fraction=len(selected)/len(batch),new_unique_positions=newly,cumulative_unique_positions=len(unique_ce),cumulative_unique_literal_texts=len(text_hashes),cumulative_CE_draws=draws,cumulative_repeat_draws=draws-len(unique_ce),root_indices=ids,text_positions=p['text_positions'],sentence_indices=selected))
        per_source={}
        for src,total in [('natural_train',inventories['natural_group_eligible_positions']),('controlled_train',len(controls))]:
            vec={idx for s,idx in unique_vec if s==src};ce={idx for s,idx in unique_ce if s==src}
            per_source[src]=dict(updates=source_updates[src],roots_drawn=sum(n for (s,g),n in root_counter.items() if s==src),unique_roots=sum(s==src for s,g in root_counter),vector_draws=sum(n for (s,i),n in sentence_seen.items() if s==src),unique_vector_positions=len(vec),CE_draws=ce_counter[src],unique_CE_positions=len(ce),eligible_positions=total,unique_CE_fraction_eligible=len(ce)/total,unique_CE_fraction_all_natural=len(ce)/len(corpus.sents) if src=='natural_train' else None,vector_seen_but_never_CE=len(vec-ce),eligible_never_vector=total-len(vec),CE_leaf_draws={str(k):leaf_ce[(src,k)] for k in range(1,5)})
        summary=dict(updates=len(plans),roots_per_update=4,sentences_per_update=256,CE_sentences_per_T_update=8 if method.endswith('-T') else 0,cumulative_CE_draws=draws,unique_position_keys=len(unique_ce),unique_literal_texts=len(text_hashes),repeat_position_draws=draws-len(unique_ce),per_source=per_source,notes='microbatch=8 was used as supervision subsampling, not as accumulation over all 256 sentences; natural/controlled updates are homogeneous')
        jsonl(ctx.out/f'{method}_per_update_coverage.jsonl',out);summaries[method]=summary;by_method[method]=unique_ce
    comparison={}
    for a,b in [('A2-V','A2-T'),('A2-T','A3-T')]:
        same=[(x['source'],x['group_indices'])==(y['source'],y['group_indices']) for x,y in zip(base_plans[a],base_plans[b])]
        comparison[a+'/'+b]=dict(same_base_batches=sum(same),updates=len(same),first_divergence=next((i+1 for i,v in enumerate(same) if not v),None))
    write(ctx.out/'historical_sampler_comparison.json',comparison)
    write(ctx.out/'coverage_summary.json',dict(inventories=inventories,methods=summaries,T_sampling_identical=all(by_method['A2-T']==by_method[m] for m in ('A3-T','B1-T','B2-T')),nominal_control_to_natural_per_position_sampling_ratio=(.25/len(controls))/(.75/inventories['natural_group_eligible_positions']),meaning_of_12239='union of sampled (split,sentence_index) position keys across the T models; not all available texts and not necessarily unique literal strings'))
    # Reproduce stored mismatches and inspect critical-span overlap without changing token IDs.
    oldmaps=rows(prepared/'training_token_span_maps.jsonl');mismatches=[]
    for r in oldmaps:
        pieces=r['tokens'][2:-1];norm,_=normalize_map(r['ref']);piece_text=''.join(pieces).replace('▁',' ').lstrip()
        if piece_text==norm:continue
        offsets,diffs=token_offsets(pieces,r['ref']);spanrow=dict(ref=r['ref']);spans=typed_spans(spanrow)
        neg=NEG.findall(r['ref']);affected=[]
        for d in diffs:
            cats=sorted({s['category'] for s in spans if any(s['start']<=p<s['end'] for p in d['original_offsets'])})
            if cats:affected.extend(cats)
            d['critical_categories']=cats
        classification='curly_apostrophe_negation_supervision_gap' if any('’' in n for n in neg) else 'dash_punctuation_UNK' if any(d['original_surface'] in ('–','—') for d in diffs) else 'quotation_UNK' if any('“' in d['original_surface'] or '”' in d['original_surface'] for d in diffs) else 'non_negating_apostrophe_UNK'
        mismatches.append(dict(split=r['split'],sentence_index=r['sentence_index'],ref=r['ref'],classification=classification,negation_spans=neg,affected_categories=sorted(set(affected)),differences=diffs,old_tokens=r['tokens'],old_weights=r['token_weights'],explanation='Vocabulary emits UNK for punctuation. Existing exact matching does not shift later known tokens, but regex misses curly-apostrophe negation. Replacement mapping and Unicode-aware negation fix weighting; glyph reconstruction remains vocabulary-limited.'))
    assert len(mismatches)==21
    jsonl(ctx.out/'alignment_21_classified.jsonl',mismatches)
    write(ctx.out/'alignment_summary.json',dict(count=len(mismatches),classes=dict(collections.Counter(r['classification'] for r in mismatches)),critical_affected_records=sum(bool(r['affected_categories']) for r in mismatches),critical_categories=dict(collections.Counter(c for r in mismatches for c in r['affected_categories'])),negation_contractions=sum(sum('’' in n for n in r['negation_spans']) for r in mismatches)))
    # Choose only complete TRAIN roots by fixed lexical richness, never by model outputs.
    # Freeze selection predicates from the first audit; loss-span repairs must not change the chosen training roots.
    selection_unit=re.compile(r'\b(?:kg|kilograms?|grams?|dollars?|euros?|USD|EUR|km|miles?|hours?|minutes?)\b|[$€£%]',re.I)
    selection_neg=re.compile(r"\b(?:not|never|no|neither|without)\b|\b\w+n['’]t\b",re.I)
    ranked=[]
    for gi,g in enumerate(corpus.groups):
        texts=[corpus.sents[int(b*16+i)] for b in g for i in range(16)]
        if max(map(len,texts))>600:continue
        text=' '.join(texts);v=20*len(DATE.findall(text))+10*len(selection_unit.findall(text))+5*len(selection_neg.findall(text))+3*len(MOD.findall(text))
        ranked.append((v,gi))
    chosen=[];conversations=set()
    for value,gi in sorted(ranked,key=lambda p:(-p[0],p[1])):
        ci=int(corpus.meta[corpus.groups[gi,0],0])
        if ci not in conversations:chosen.append(gi);conversations.add(ci)
        if len(chosen)==2:break
    selected=[];labels=[]
    for root_index,gi in enumerate(chosen):
        rs=corpus.rows(corpus.groups[gi:gi+1])
        for r in rs:r.update(diagnostic_root=root_index,source_kind='natural_train',source_group_index=int(gi));selected.append(r)
        labels.append(dict(root=root_index,source='train',group_index=int(gi),blocks=corpus.groups[gi].tolist(),conversation_id=int(corpus.meta[corpus.groups[gi,0],0])))
    for r in controls[:64]:selected.append(dict(r,diagnostic_root=2,source_kind='controlled_train',source_group_index=0))
    labels.append(dict(root=2,source='controlled_train',group_index=0,sentence_indices=[0,63]))
    assert len(selected)==192 and all(r['split'] in ('train','controlled_train') for r in selected)
    jsonl(ctx.out/'fixed_train_rows.jsonl',selected);write(ctx.out/'fixed_train_roots.json',labels)
    # Predeclare diagnostic facts and selection protocol before any free-generation output.
    counts=collections.Counter(s['category'] for r in selected for s in typed_spans(r))
    assert all(counts[c]>0 for c in ('name','number','unit','negation','date','modification'))
    write(ctx.out/'selection_protocol.json',dict(selection='two natural train complete roots chosen by frozen lexical richness plus controlled_train root 0',roots=3,sentences=192,split='train only',category_span_counts=dict(counts),max_updates=2000,max_training_gpu_seconds=1800,checkpoints=[0,25,50,100,200,400,800,1200,1600,2000],convergence_rule='two consecutive checkpoints: weighted CE within 0.05 of full SONAR CE AND controlled exact fact-slot score >= full SONAR AND numeric hits >= ceiling-1 with extras <= ceiling+1; otherwise finish bounded run',no_generalization_claim=True))
    protected={}
    for p in [ctx.data/'mu.npy',ctx.data/'sigma.npy',ctx.data/'ops/pca.npz',ctx.data/'train_sents.json',ctx.data/'train_meta.npy',hist/'report.md']:
        protected[str(p)]=sha(p)
    write(ctx.out/'protected_inputs.json',protected)
    return dict(roots=3,sentences=192,historical_unique_positions=summaries['A2-T']['unique_position_keys'],alignment_classes=dict(collections.Counter(r['classification'] for r in mismatches)))
