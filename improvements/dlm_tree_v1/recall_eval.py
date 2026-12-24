"""Static and streaming inference from root tensors alone."""
from collections import defaultdict
from contextlib import ExitStack
import json
import time
import torch
from .config import DATA, read, rows, save, table
from .models import modules, macro_slots
from .tree_algo import Shape, Root, build, incremental_insert
from .train import token_info, encode, centered_semantic
from .dlm_backbone import MACRO
from .tree_algo import children
import hashlib

STATIC = {
    '1':(True,3,1,1,False), '2':(True,3,4,8,False),
    '3':(False,3,4,1,False), '4':(False,3,4,8,False), '5':(False,3,4,8,True),
    '4_once':(False,3,1,8,False),
    **{f'5_k{k}':(False,3,4,k,True) for k in [1,2,4]},
    **{f'5_d{d}':(False,d,4,8,True) for d in [1,2]},
    **{f'4_d{d}':(False,d,4,8,False) for d in [1,2]},
    **{f'2_d{d}':(True,d,4,8,False) for d in [1,2]}}
STREAM = {'stream4':STATIC['4'], 'stream5':STATIC['5']}



def protocol(run):
    questions = list(rows(DATA/'locomo_qa_blocks.jsonl'))
    excluded = [q['qa_id'] for q in questions if not q['sent_ids']]
    keep = [q for q in questions if q['sent_ids']]
    counts = {c:sum(q['category']==c for q in questions) for c in range(1,6)}
    save(run/'protocol.json', dict(total=len(questions), excluded_empty_mapped_evidence=excluded,
        empty_raw_evidence=[q['qa_id'] for q in questions if not q['evidence']],
        categories=counts, eligible=len(keep), splits='all 10 conversations, final evaluation only',
        fact='micro mean of per-question F1, EM, ROUGE-L for categories 1..4',
        adversarial='category 5 exact refusal rate only',temperature=0,do_sample=False,
        recall='fraction of gold sentence IDs in retrieved events, before Reader',
        semantic='MSC train-centered DLM cosine of recall vs evidence',
        date_format='[Session Date: DATE]',oracle='top 2 raw blocks by MSC train-centered frozen DLM cosine',
        depth=[1,2,3],steps=[1,2,4,8],beam=2,internal_beam=4,temporal_prior=.03))
    if len(questions)!=1986 or len(excluded)!=12 or counts[5]!=446:
        raise RuntimeError('LoCoMo protocol mismatch')
    return keep


def dates(meta, events):
    if meta.kids:
        raise ValueError('Only leaves carry a session date')
    values = [events[meta.key]['date']]
    return ' '.join('[Session Date: '+v.split(' on ')[-1].replace(',','')+']' for v in values)


def indices(meta):
    if not meta.kids:
        return [meta.key]
    return [i for child in meta.kids for i in indices(child)]


def raw_blocks(conv, sentences):
    out = []
    for b in read(DATA/'locomo_block_time.json')['blocks']:
        if b['conv'] != conv:
            continue
        ids = list(range(16*b['block'],16*b['block']+16))
        body = []
        previous = None
        for i,s in zip(ids,b['sentence_sessions']):
            if s != previous:
                date = b['sessions'][str(s)].split(' on ')[-1].replace(',','')
                body.append('[Session Date: '+date+']')
                previous = s
            body.append(sentences[i])
        out.append((ids,'\n'.join(body)))
    return out


def embeddings(dlm,net, texts):
    return torch.cat([centered_semantic(dlm,net,texts[i:i+8]) for i in range(0,len(texts),8)])


def navigate_batch(roots, questions, net, steps, beam=2, internal_beam=4):
    """Independent per-query beam search. Batch only the current frontier."""
    head = net.once if steps == 1 else net.split
    routes = net.route_head(torch.cat([r.z for r in roots]))
    top = (questions @ routes.flatten(0,1).T).view(len(questions),len(roots),routes.size(1)).amax(-1).topk(min(internal_beam, len(roots))).indices.tolist()
    active = [[(roots[i], roots[i], None, None) for i in row] for row in top]
    while True:
        internal = [n.z for row in active for n, *_ in row if n.meta.kids]
        if not internal:
            return [row[:beam] for row in active]
        a, b = head(torch.cat(internal), steps)
        split = iter(zip(a.split(1), b.split(1)))
        candidates = []
        for row in active:
            options = []
            for state in row:
                node, root = state[:2]
                if not node.meta.kids:
                    options.append(state)
                    continue
                left, right = [Root(m, z) for m, z in zip(node.meta.kids, next(split))]
                options.extend([(left, root, right, node), (right, root, left, node)])
            candidates.append(options)
        lengths = [len(row) for row in candidates]
        routes = net.route_head(torch.cat([n.z for row in candidates for n, *_ in row]))
        distances = [(r @ q).amax(-1) for r, q in zip(routes.split(lengths), questions)]
        scores = torch.nn.utils.rnn.pad_sequence(distances, batch_first=True, padding_value=-torch.inf)
        top = scores.topk(min(internal_beam,scores.size(1))).indices.tolist()
        active = [[row[i] for i in idx if i < len(row)] for row,idx in zip(candidates,top)]


def decode_frontier(dlm,net, hits, cache, k, co, traces, steps=4):
    # Only decoded strings survive the batch. Do not cache recovered latent vectors.
    for macro in (False, True):
        pending = {}
        for row in hits:
            for node, root, sibling, parent in row:
                states = [root] if macro else [node]
                if macro and traces and sibling is not None:
                    states.append(parent)
                if not macro and co and sibling is not None:
                    states.append(sibling)
                for state in states:
                    key = (state.meta,k,macro)
                    if key not in cache:
                        pending[key] = state.z
        keys = list(pending)
        options = dict(prompt=MACRO,length=32) if macro else {}
        for start in range(0,len(keys),32):
            batch = keys[start:start+32]
            states = torch.cat([pending[key] for key in batch])
            if macro:
                features = macro_slots(net.once if steps==1 else net.split,states,
                                       shapes=[key[0] for key in batch],steps=steps)
                results = dlm.recall(net.macro_head(features),steps=k,**options)
            else:
                lengths = net.length_head(states).round().long().clamp(12,96)
                results = dlm.recall(states,steps=k,target_lengths=lengths)
            cache.update(zip(batch,results,strict=True))


@torch.inference_mode()
def recall(run, dlm, streaming=False):
    net = modules(dlm.dim,dlm.norm,dlm.emb)
    checkpoint = torch.load(run/'phaseB.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(checkpoint['net'])
    dlm.enc_lora.load_state_dict(checkpoint['enc_lora'])
    del checkpoint
    dlm.requires_grad_(False).eval()
    dlm.set_enc(False)
    net.to(dlm.device).requires_grad_(False).eval()
    info,_ = token_info(dlm,run)
    if not streaming:
        from .train import audit_split
        audit_split(run, dlm, net, info, 'locomo')
    by_conv = defaultdict(list)
    for e in rows(run/'locomo.jsonl'):
        by_conv[e['conv']].append(e)
    sentences = read(DATA/'test_sents.json')
    questions = protocol(run) if not streaming else [
        q for q in rows(DATA/'locomo_qa_blocks.jsonl') if q['sent_ids']]
    configs = STREAM if streaming else STATIC
    names = list(configs) if streaming else ['0','Oracle',*configs]
    out = run/'recalled_memories'
    out.mkdir(exist_ok=True)
    timings = []
    with ExitStack() as stack:
        files = {g:stack.enter_context((out/(g+'.jsonl')).open('w')) for g in names}
        for conv in sorted(by_conv):
            events = sorted(by_conv[conv],key=lambda e:(e['session'],e['ids'][0]))
            qs = [q for q in questions if q['conv']==conv]
            gold = embeddings(dlm,net,['\n'.join(sentences[i] for i in q['sent_ids']) for q in qs])
            queries = embeddings(dlm,net,[q['question'] for q in qs])
            pending_rows = defaultdict(list)
            def flush(g):
                batch = pending_rows[g]
                if not batch:
                    return
                if g!='0':
                    h = embeddings(dlm,net,[row['memory'] for j,row in batch])
                    sims = (h*gold[[j for j,row in batch]]).sum(-1).tolist()
                    for (_,row),sim in zip(batch,sims):
                        row['semantic'] = sim
                for _,row in batch:
                    print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=files[g])
                batch.clear()
            def write(g,j,memory,ids,**extra):
                q = qs[j]
                if g in configs and ('<|' in memory or '|>' in memory):
                    raise RuntimeError('Control token detected in Reader evidence')
                target = set(q['sent_ids'])
                row = dict(qid=q['qa_id'],conv=conv,category=q['category'],question=q['question'],
                           answer=q.get('answer'),memory=memory,selected_ids=sorted(ids),
                           recall=len(target.intersection(ids))/len(target) if g!='0' else None,
                           semantic=None,**extra)
                pending_rows[g].append((j,row))
                if len(pending_rows[g])==8:
                    flush(g)
            if not streaming:
                original = raw_blocks(conv,sentences)
                raw = embeddings(dlm,net,[x[1] for x in original])
                sims = queries @ raw.T
                for j, top in enumerate(sims.topk(2).indices.tolist()):
                    write('0',j,'',set())
                    write('Oracle',j,'\n'.join(original[i][1] for i in sorted(top)),
                          {v for i in top for v in original[i][0]})
                flush('0')
                flush('Oracle')
                del raw,sims
            caches = defaultdict(dict)
            def decode(node,k,macro=False):
                key = (node.meta,k,macro)
                return cache[key]
            topology = None
            for g,(chain,depth,steps,k,co) in configs.items():
                if topology != (chain,depth):
                    caches.clear()
                    roots = []
                    topology = chain,depth
                    if streaming:
                        for i,event in enumerate(events):
                            torch.cuda.synchronize()
                            start = time.perf_counter()
                            z = encode(dlm,net,[event['text']],info,semantic=False)[0]
                            count = incremental_insert(roots,Root(Shape(i,i,i),z),net,depth)
                            del z
                            torch.cuda.synchronize()
                            timings.append(dict(conv=conv,session=event['session'],event=i,
                                ms=(time.perf_counter()-start)*1000,merges=count,roots=len(roots)))
                    else:
                        leaves = []
                        for start in range(0,len(events),8):
                            z = encode(dlm,net,[e['text'] for e in events[start:start+8]],info,semantic=False)[0]
                            leaves.extend(Root(Shape(i,i,i),v.clone())
                                          for i,v in enumerate(z.split(1),start))
                            del z
                        roots = build(leaves,net,depth,chain)
                        if len(roots) != (len(events)+2**depth-1)//2**depth:
                            raise RuntimeError('root count')
                cache = caches[steps]
                for start in range(0,len(queries),48):
                    frontier = navigate_batch(roots,queries[start:start+48],net,steps)
                    if co:
                        # A promoted singleton may have an internal sibling. Descend it
                        # with the same query instead of attaching a mixed date to it.
                        for q,row in zip(queries[start:start+48],frontier):
                            for i,(node,root,sib,parent) in enumerate(row):
                                while sib is not None and sib.meta.kids:
                                    options = children(sib,net,steps)
                                    scores = (net.route_head(torch.cat([n.z for n in options])) @ q).amax(-1)
                                    sib = options[int(scores.argmax())]
                                row[i] = node,root,sib,parent
                    decode_frontier(dlm,net,frontier,cache,k,co,g=='5',steps)
                    for j,hits in enumerate(frontier,start):
                        selected, macros, traces = {},{},[]
                        for node,root,sibling,parent in hits:
                            macros[root.meta] = decode(root,k,True)[-1]
                            selected[node.meta] = node
                            if co and sibling is not None:
                                selected[sibling.meta] = sibling
                            if g=='5' and sibling is not None:
                                traces.append(dict(early_late=[events[i]['text'] for i in
                                    sorted(indices(node.meta)+indices(sibling.meta))],
                                    parent=decode(parent,k,True)[-1],steps=decode(node,k)))
                        ordered = sorted(selected,key=lambda m:m.lo)
                        memories = [dates(m,events)+'\n'+decode(selected[m],k)[-1] for m in ordered]
                        ids = {v for m in ordered for i in indices(m) for v in events[i]['ids']}
                        fingerprint = hashlib.sha256(torch.cat([n.z for n,*_ in hits]).float().cpu().numpy().tobytes()).hexdigest()
                        write(g,j,'\n'.join(memories),ids,latent_sha256=fingerprint,
                              trajectories=traces,leaf_steps=[decode(selected[m],k) for m in ordered],
                              root_text=list(macros.values()))
                        del hits,selected,node,root,sibling,parent
                    del frontier
                flush(g)
                files[g].flush()
                print('recall',conv,g,len(qs),flush=True)
    if streaming:
        if len(by_conv)!=10 or max(t['merges'] for t in timings)>3:
            raise RuntimeError('Incremental depth/coverage violation')
        table(run/'insertions.csv',timings)
    for name in names:
        if sum(1 for _ in rows(out/(name+'.jsonl'))) != len(questions):
            raise RuntimeError('Incomplete recall group '+name)

    if not streaming:
        for a,b,c in zip(*(rows(out/(name+'.jsonl')) for name in ('3','4','5')),strict=True):
            if len({(x['qid'],x['latent_sha256']) for x in (a,b,c)})!=1 or a['selected_ids']!=b['selected_ids']:
                raise RuntimeError('Unpaired retrieval in groups 3/4/5')
        save(run/'orthogonality.json',dict(identical_base_leaf_tensors=True,questions=len(questions),
                                           mean_end_tokens=0,groups=['3','4','5']))
