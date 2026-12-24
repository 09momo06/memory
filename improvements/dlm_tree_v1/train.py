"""MSC-only training. No test inputs or evaluation prompts are used here."""
from collections import defaultdict
import math
import random
import time
import torch
import torch.nn.functional as F
from .config import ROOT, SEED, read, rows, save, table, sha
from .filter_chunk import words, SOCIAL
from .models import modules, macro_slots
from .dlm_backbone import MACRO
import hashlib
from .tree_algo import pairs
from .qa_reader import score


def token_info(dlm, run):
    idf = read(run/'msc_information.json')
    def value(piece):
        terms = words(piece)
        return max((idf.get(w, 12.) for w in terms if w not in SOCIAL), default=0.)
    values = [value(dlm.tok.decode([i])) for i in range(len(dlm.tok))]
    return torch.tensor(values, device=dlm.device), idf


@torch.no_grad()
def fit_semantic(dlm,net,texts):
    dlm.set_enc(False)
    vectors = torch.cat([dlm.semantic(texts[i:i+32]) for i in range(0,len(texts),32)])
    net.sem_mean.copy_(vectors.float().mean(0,keepdim=True))


def centered_semantic(dlm,net,texts):
    return F.normalize(dlm.semantic(texts)-net.sem_mean,dim=-1)


def encode(dlm,net,texts,info,with_gate=False,semantic=True):
    ids,pad = dlm.batch(texts,length=95)
    dlm.set_enc(False)
    z = net.leaf(dlm,ids,info[ids],pad,return_gate=with_gate)
    return z, centered_semantic(dlm,net,texts) if semantic else None


def inject(texts, pool, rng, fixed=None):
    noisy = []
    for text in texts:
        lines = text.splitlines()
        for phrase in rng.sample(pool, fixed or rng.randint(1, 2)):
            lines.insert(rng.randrange(len(lines)+1), phrase)
        noisy.append('\n'.join(lines))
    return noisy


def chat_loss(route_head, clean, noisy):
    latent = 1 - F.cosine_similarity(noisy, clean.detach(), dim=-1).mean()
    # Cast the route head under autograd before detaching the teacher. Otherwise autocast
    # can reuse a no-grad copy of that weight for the entire training step.
    prediction = route_head.leaf(noisy)
    target = route_head.leaf(clean).detach()
    route = 1 - F.cosine_similarity(prediction, target, dim=-1).mean()
    return latent + .5 * route


def regularize(dlm, net, texts, info, pool, z, gate, pad, stats):
    sparse = gate[~pad].mean()
    chat = z.new_zeros(())
    if pool:
        noisy, _ = encode(dlm, net, inject(texts, pool, random), info,semantic=False)
        chat = chat_loss(net.route_head, z, noisy)
    stats.update(gate=sparse.detach(), chat=chat.detach())
    return .02 * sparse + .20 * chat


@torch.no_grad()
def audit_split(run, dlm, net, info, split):
    # The LoCoMo branch is invoked only by the final static evaluation worker.
    rng = random.Random(SEED)
    pool = read(run/'msc_chitchat_pool.json')
    if split == 'msc_valid':
        texts = read(run/'validation_sample.json')
    elif split == 'locomo':
        texts = rng.sample([x['text'] for x in rows(run/'locomo.jsonl')], 200)
    else:
        raise ValueError(split)
    assert len(texts) == 200
    net.eval()
    dlm.set_enc(False)
    lexical = torch.tensor([bool(words(dlm.tok.decode([i]))) for i in range(len(dlm.tok))],
                           device=dlm.device)
    def representations(blocks):
        ids, pad = dlm.batch(blocks, length=95)
        h = dlm.hidden(dlm.emb(ids), pad)
        z, gate = net.leaf(dlm, ids, info[ids], pad, return_gate=True)
        pooled = (h.float() * (~pad).unsqueeze(-1)).sum(1) / (~pad).sum(1, keepdim=True)
        off = net.leaf(dlm,ids,info[ids],pad,gate_enabled=False)
        return z, gate, pooled, ids, pad, off
    content_sum = social_sum = cosine = baseline = 0.
    content_n = social_n = 0
    centered = off_raw = off_centered = 0.
    mu = net.merge.space.mu_z
    def similarity(x,y):
        return F.cosine_similarity(x,y,dim=-1).mean(-1).sum().item()
    for start in range(0, len(texts), 8):
        clean = texts[start:start+8]
        z, g, h, ids, pad, off = representations(clean)
        nz, _, nh, _, _, noisy_off = representations(inject(clean, pool, rng, fixed=2))
        centered += similarity(z-mu,nz-mu)
        off_raw += similarity(off,noisy_off)
        off_centered += similarity(off-mu,noisy_off-mu)
        content = ~pad & (info[ids] > 0)
        social = ~pad & lexical[ids] & (info[ids] == 0)
        content_sum += g[content].sum().item()
        content_n += content.sum().item()
        social_sum += g[social].sum().item()
        social_n += social.sum().item()
        cosine += F.cosine_similarity(z, nz, dim=-1).mean(-1).sum().item()
        baseline += F.cosine_similarity(h, nh, dim=-1).sum().item()
    path = run/'chitchat_suppression_audit.json'
    audit = read(path) if path.exists() else {}
    c, s = content_sum / content_n, social_sum / social_n
    audit[split] = dict(n=len(texts), seed=SEED, injection_count=2, content_gate=c, social_gate=s,
                        content_tokens=content_n, social_tokens=social_n, suppression_ratio=c/s,
                        cosine=cosine/len(texts), mean_pool_cosine=baseline/len(texts),
                        centered_cosine=centered/len(texts),gate_off_cosine=off_raw/len(texts),
                        gate_off_centered_cosine=off_centered/len(texts),
                        gate_on_minus_off=(cosine-off_raw)/len(texts),
                        centered_gate_on_minus_off=(centered-off_centered)/len(texts),
                        centering='same frozen MSC train slot mean mu_z, identical paired injections',
                        gate_scale=net.leaf.gate_scale.item(), gate_bias=net.leaf.gate_bias.item(),
                        baseline='uniform mean of nonpadding frozen final hidden states')
    save(path, audit)


def nce(q, routes):
    return F.cross_entropy(q @ routes.T / .07, torch.arange(len(q),device=q.device))


def reconstruction(dlm,z,texts,info,macro=False,**kwargs):
    ids,pad = dlm.batch_targets(texts,32 if macro else 96)
    if macro:
        kwargs['prompt'] = MACRO
    return dlm.loss(z,ids,pad,info[ids],**kwargs)


def route_loss(head,z,descendants):
    """Each query matches its best prototype, competing against the other nodes."""
    r = head(z.detach())
    q = descendants.detach().flatten(0,1)
    scores = (q @ r.flatten(0,1).T).view(len(q),len(z),r.size(1)).float().amax(-1)
    label = torch.arange(len(z),device=z.device).repeat_interleave(descendants.size(1))
    positives = scores.gather(1,label[:,None])
    return 1-positives.mean() + .15*F.cross_entropy(scores/.07,label)


def pairwise(z):
    v = F.normalize(z.float().mean(1),dim=-1)
    return (v @ v.T)[~torch.eye(len(z),dtype=torch.bool,device=z.device)]


def phase_a(dlm,net,texts,info,pool,stats):
    (z,g),sem = encode(dlm,net,texts,info,True)
    _,pad = dlm.batch(texts,length=95)
    reg = regularize(dlm,net,texts,info,pool,z,g,pad,stats)
    div = F.relu(pairwise(z)-.35).mean()
    leaf = net.route_head.leaf(z)
    route = 1-(leaf*sem).sum(-1).mean()+.15*nce(leaf,sem)
    stats.update(div=div.detach(),route=route.detach())
    return reconstruction(dlm,z,texts,info)+.4*route+reg+.20*div


@torch.no_grad()
def validate(dlm,net,valid,info,generate=200,batch=16):
    net.eval()
    stats,slots,samples = [],[],[]
    with torch.random.fork_rng(devices=[0] if dlm.device.type=='cuda' else []):
        torch.manual_seed(SEED)
        for start in range(0,len(valid),batch):
            texts = valid[start:start+batch]
            z,sem = encode(dlm,net,texts,info)
            ids,pad = dlm.batch_targets(texts)
            draw = dlm.corruption(pad)
            a,b = [dlm.loss(cond,ids,pad,info[ids],corruption=draw,nll='stats')
                   for cond in (z,torch.zeros_like(z))]
            sim,rouge = 0.,[]
            if start<generate:
                n = min(len(texts),generate-start)
                pred = [trace[-1] for trace in dlm.recall(z[:n],steps=8)]
                sim = (centered_semantic(dlm,net,pred)*sem[:n]).sum(-1).sum().item()
                rouge = [score(x,y,1)['rouge_l'] for x,y in zip(pred,texts)]
                samples.extend(dict(source=y,generated=x,rouge_l=v) for x,y,v in zip(pred,texts,rouge))
            slots.append(z)
            stats.append([*a.tolist(),*b.tolist(),sim,sum(rouge)])
    aa,n,sa,sn,bb,_,sb,_,sim,rouge = torch.tensor(stats,dtype=torch.float64).sum(0).tolist()
    z = torch.cat(slots)
    return dict(nll=aa/n,zero_nll=bb/n,reduction=1-aa/bb,salient_nll=sa/sn,
                zero_salient_nll=sb/sn,salient_reduction=1-sa/sb,salient_min=.75,
                masked=int(n),salient_masked=int(sn),semantic=sim/len(samples),generated=len(samples),
                rouge_l=rouge/len(samples),blocks=len(valid),pairwise_z_cos=pairwise(z).mean().item(),
                slot_norm=z.norm(dim=-1).mean().item()),samples


def phase_a_pass(g):
    return (max(g['nll_drop'],g['salient_nll_drop'])>=.25 and
            g['pairwise_z_cos']<.70 and g['rouge_l']>=.25)


def phase_b_pass(g):
    return (g['split_leaf_cos']>=.75 and g['split_leaf_cos']>g['once_leaf_cos']
            and g['route_top2']>=.60 and 0<=g['length_mae']<=10.)


def levels(net,z,sem):
    """Group consecutive eights by conversation, then greedily pair within each tree."""
    layers = [z]
    targets = [sem[:,None,:]]
    orders = []
    for size in (8,4,2):
        # Do not cache detached low-precision weights before the supervised pass.
        with torch.no_grad(), torch.autocast(z.device.type, enabled=False):
            routes = net.route_head(layers[-1].float()).cpu()
            order = [offset+i for offset in range(0,len(routes),size)
                     for edge in sorted(pairs(routes[offset:offset+size])) for i in edge]
        idx = torch.tensor(order,device=z.device)
        orders.append(idx)
        left,right = idx[::2],idx[1::2]
        layers.append(net.merge(layers[-1][left],layers[-1][right]))
        targets.append(torch.cat((targets[-1][left],targets[-1][right]),1))
    return layers,targets,orders


def recover(head,root,orders,steps):
    result = [root]
    for order in reversed(orders):
        a,b = head(result[0],steps)
        children = torch.stack([a,b],1).flatten(0,1)
        result.insert(0,children[order.argsort()])
    return result


def alignment(restored,layers):
    terms = [F.mse_loss(h,z.detach()) + (1-F.cosine_similarity(h,z.detach(),dim=-1).mean())
             for h,z in zip(restored[:3],layers[:3])]
    return terms[0]+.5*(terms[1]+terms[2])


def macro_loss(dlm,net,layers,orders,texts,info,idf):
    # Sample one parent at each depth. Use an extractive MSC utterance per child.
    descendants = [[i] for i in range(len(texts))]
    states,targets = [],[]
    def salient(ids):
        lines = [line for i in ids for line in texts[i].splitlines()]
        best = max(lines,key=lambda x:sum(idf.get(w,12.) for w in words(x) if w not in SOCIAL))
        return best.split()[:13]
    for depth,(layer,order) in enumerate(zip(layers[1:],orders),1):
        links = order.view(-1,2).tolist()
        idx = random.randrange(len(links))
        a,b = links[idx]
        states.append(macro_slots(net.split,layer[idx:idx+1].detach(),depth=depth)[0])
        targets.append(' '.join(salient(descendants[a])+salient(descendants[b])))
        descendants = [descendants[i]+descendants[j] for i,j in links]
    return reconstruction(dlm,net.macro_head(torch.stack(states)),targets,info,macro=True)


def length_loss(dlm,head,z,restored,texts):
    _,pad = dlm.batch_targets(texts,96)
    target = (~pad).sum(1).float()
    return .5*(F.smooth_l1_loss(head(z.detach()),target) +
               F.smooth_l1_loss(head(restored.detach()),target))


def tree_loss(dlm,net,z,sem,texts,info,idf,stats,decode=True):
    layers,targets,orders = levels(net,z,sem)
    restored = recover(net.split,layers[-1],orders,4)
    once = recover(net.once,layers[-1].detach(),orders,1)
    latent = alignment(restored,layers)
    control = alignment(once,layers)
    with torch.no_grad():
        unbalanced = net.merge(layers[2][:8].detach(),z[:8])
    branches = [*layers,*restored[:3],unbalanced]
    refs = [*targets,*targets[:3],torch.cat((targets[2][:8],targets[0][:8]),1)]
    route = torch.stack([route_loss(net.route_head,x,t) for x,t in zip(branches,refs)]).mean()
    stats.update(route=route.detach(),latent=latent.detach(),control=control.detach())
    size = length_loss(dlm,net.length_head,z,restored[0],texts)
    stats['length'] = size.detach()
    loss = latent+control+.5*route+.01*size
    if decode:
        macro = macro_loss(dlm,net,layers,orders,texts,info,idf)
        stats.update(macro=macro.detach())
        loss = loss+.05*macro
    return loss


@torch.no_grad()
def validate_tree(dlm,net,groups,info):
    """Use all complete, disjoint depth-3 trees per validation conversation."""
    from .tree_algo import Root,Shape,build
    from .recall_eval import navigate_batch
    net.eval()
    cos,once_cos,hits = [],[],[]
    errors,restored_errors = [],[]
    for group in groups:
        texts = group
        z,sem = [torch.cat(t) for t in zip(*(encode(dlm,net,texts[j:j+16],info)
                                          for j in range(0,len(texts),16)))]
        target = (~dlm.batch_targets(texts,96)[1]).sum(1)
        errors.extend((net.length_head(z)-target).abs().tolist())
        n = len(z)//8*8
        if n:
            layers,_,orders = levels(net,z[:n],sem[:n])
            for head,k,values in [(net.split,4,cos),(net.once,1,once_cos)]:
                h = recover(head,layers[-1],orders,k)[0]
                if k==4:
                    restored_errors.extend((net.length_head(h)-target[:n]).abs().tolist())
                values.extend(F.cosine_similarity(h,z[:n],dim=-1).mean(1).tolist())
        roots = build([Root(Shape(i,i,i),a) for i,a in enumerate(z.split(1))],net)
        for start in range(0,len(texts),16):
            rows_ = navigate_batch(roots,sem[start:start+16],net,4)
            hits.extend(i in [x[0].meta.key for x in row] for i,row in enumerate(rows_,start))
    return dict(split_leaf_cos=sum(cos)/len(cos),once_leaf_cos=sum(once_cos)/len(once_cos),
                route_top2=sum(hits)/len(hits),valid_leaves=len(cos),valid_queries=len(hits),valid_conversations=len(groups),
                length_mae=sum(errors)/len(errors),restored_length_mae=sum(restored_errors)/len(restored_errors),
                query='MSC train-centered frozen MSC block semantic, internal beam 4, final top 2')


@torch.no_grad()
def validate_canvas(run,dlm,net,valid,info):
    samples = []
    for start in range(0,len(valid),16):
        texts = valid[start:start+16]
        z,_ = encode(dlm,net,texts,info,semantic=False)
        target = (~dlm.batch_targets(texts,96)[1]).sum(1)
        predicted = net.length_head(z).round().long().clamp(12,96)
        outputs = dlm.recall(z,steps=8,target_lengths=predicted)
        for text,n,estimate,trace in zip(texts,target.tolist(),predicted.tolist(),outputs,strict=True):
            result = trace[-1]
            samples.append(dict(source=text,generated=result,true_length=n,predicted_length=estimate,
                                words=len(result.split()),rouge_l=score(result,text,1)['rouge_l']))
    if len(samples)!=200:
        raise RuntimeError('Incomplete full-canvas validation')
    save(run/'validation_canvas.json',samples)
    return dict(full_mask_rouge_l=sum(s['rouge_l'] for s in samples)/len(samples),
                avg_generated_words=sum(s['words'] for s in samples)/len(samples),
                generated_blocks=len(samples))


def groups_for(path):
    data = defaultdict(list)
    for event in rows(path):
        data[event['conv']].append(event['text'])
    return list(data.values())


@torch.no_grad()
def precompute(dlm,net,groups,info):
    texts,group_ids = [],[]
    for g in groups:
        group_ids.append(range(len(texts),len(texts)+len(g)))
        texts.extend(g)
    zs = torch.empty(len(texts),net.leaf.mem_queries.size(1),dlm.dim,dtype=torch.bfloat16)
    ss = torch.empty(len(texts),dlm.dim)
    for start in range(0,len(texts),32):
        z,s = encode(dlm,net,texts[start:start+32],info)
        zs[start:start+len(z)].copy_(z)
        ss[start:start+len(z)].copy_(s)
        if start%16384==0:
            print('frozen MSC cache',start,len(texts),flush=True)
    return texts,group_ids,zs,ss


@torch.no_grad()
def fit_subspace(net,zs,sample_size=16384):
    space = net.merge.space
    dim = zs.size(-1)
    if len(zs)*zs.size(1)<sample_size or sample_size<dim:
        raise ValueError('Need enough MSC slots for a full orthogonal basis')
    # Reduce the entire cache in chunks instead of materializing a second FP32 cache.
    total = torch.zeros_like(space.mu_z,dtype=torch.float64,device='cpu')
    for chunk in zs.split(512):
        total += chunk.float().sum(0,keepdim=True)
    space.mu_z.copy_(total/len(zs))
    idx = torch.tensor(random.Random(SEED).sample(range(zs.size(0)*zs.size(1)),sample_size))
    sample = zs.flatten(0,1)[idx].to(space.V.device,dtype=torch.float32)
    sample -= space.mu_z[0,idx.to(space.V.device)%zs.size(1)]
    options = dict(driver='gesvd') if sample.is_cuda else {}
    _,s,vh = torch.linalg.svd(sample,full_matrices=False,**options)
    space.V.copy_(vh.T.contiguous())
    orth = (vh @ vh.T-torch.eye(dim,device=vh.device)).abs().max().item()
    if not math.isfinite(orth) or orth>1e-3:
        raise RuntimeError('Invalid MSC subspace')
    # Each interleaved band at depth 3 represents a different leaf in the same
    # principal coordinates. Initialize from the trained full-spectrum map.
    weight = net.route_head.leaf_proj[-1].weight @ space.V[:,:dim//8]
    for branch in net.route_head.proto_proj:
        branch[-1].weight.copy_(weight)
        branch[-1].bias.zero_()
    return dict(source='MSC train',leaves=len(zs),sampled_slots=sample_size,seed=SEED,
                orthogonality_max_error=orth,mean_norm=space.mu_z.norm().item(),
                energy={str(d):float(s[:d].square().sum()/s.square().sum())
                        for d in (dim//8,dim//4,dim//2)})


def freeze_phase(net,dlm,phase):
    net.requires_grad_(False).eval()
    dlm.requires_grad_(False).eval()
    active = ([net.leaf,dlm.enc_lora,net.route_head.leaf_proj] if phase=='A'
              else [net.merge,net.split,net.once,net.route_head,net.macro_head,net.length_head])
    for module in active:
        module.requires_grad_(True).train()
    return [p for m in active for p in m.parameters()]


def frozen_digest(*modules_):
    h = hashlib.sha256()
    for module in modules_:
        if module.training or any(p.requires_grad for p in module.parameters()):
            raise RuntimeError('Phase B freeze violation')
        for p in module.parameters():
            h.update(p.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()

@torch.no_grad()
def reuse_phase_a(run,dlm,net,original):
    from shutil import copyfile
    source = run.parent/'20261217_112202'
    status = read(source/'status.json')
    stage = status['stage2_train_msc']
    if stage['status']!='PASS' or status['version']!='1.4':
        raise RuntimeError('Unverified Phase A source')
    for name in ('phaseA.pt','frozen_A.json','training_gate.json','validation_2400.json'):
        if sha(source/name)!=stage['sha256'][name]:
            raise RuntimeError('Phase A source digest mismatch: '+name)
    for name in ('train.jsonl','valid.jsonl','msc_information.json','msc_chitchat_pool.json'):
        if sha(run/name)!=status['stage1_chunk_audit']['sha256'][name]:
            raise RuntimeError('MSC split or preprocessing changed: '+name)
    if sha(run/'validation_sample.json')!=stage['sha256']['validation_sample.json']:
        raise RuntimeError('Validation sample changed')
    old = read(source/'training_gate.json')
    if not (old['phase_a']==2400 and old['phase_a_pass'] and phase_a_pass(old)):
        raise RuntimeError('Invalid Phase A gate')
    checkpoint = torch.load(source/'phaseA.pt',map_location='cpu',weights_only=True,mmap=True)
    net.leaf.load_state_dict({k[5:]:v for k,v in checkpoint['net'].items() if k.startswith('leaf.')})
    net.sem_mean.copy_(checkpoint['net']['sem_mean'])
    dlm.enc_lora.load_state_dict(checkpoint['enc_lora'])
    net.requires_grad_(False).eval()
    dlm.requires_grad_(False).eval()
    dlm.set_enc(False)
    current = dlm.digest()
    frozen = read(source/'frozen_A.json')
    if not (current==original==frozen['initial']==frozen['current']==old['frozen']):
        raise RuntimeError('Frozen LLaDA SHA256 mismatch after Phase A loading')
    save(run/'frozen_A.json',dict(initial=original,current=current))
    # Byte-identical independent snapshot. Do not hardlink into the protected run.
    tmp = run/'phaseA.pt.tmp'
    copyfile(source/'phaseA.pt',tmp)
    if sha(tmp)!=stage['sha256']['phaseA.pt']:
        raise RuntimeError('Snapshot digest mismatch')
    tmp.replace(run/'phaseA.pt')
    save(run/'phaseA_reuse.json',dict(source=str((source/'phaseA.pt').relative_to(ROOT)),source_run=source.name,
        sha256=stage['sha256']['phaseA.pt'],base_sha256=current,msc_train_only=True,
        source_steps=2400,local_steps=0,frozen=['leaf','sem_mean','enc_lora'],
        source_validation_sha256=stage['sha256']['validation_2400.json']))
    return {k:old[k] for k in ('phase_a','phase_a_pass','nll_drop','salient_nll_drop',
                                'pairwise_z_cos','rouge_l','semantic_samples','sem_mean_norm')}


def train(run,dlm,nf4):
    start = time.monotonic()
    train_groups = groups_for(run/'train.jsonl')
    valid_groups = groups_for(run/'valid.jsonl')
    flat = [s for g in train_groups for s in g]
    valid = random.Random(SEED).sample([s for g in valid_groups for s in g],200)
    save(run/'validation_sample.json',valid)
    info,idf = token_info(dlm,run)
    net = modules(dlm.dim,dlm.norm,dlm.emb).to(dlm.device)
    original = dlm.digest()
    gate = dict(passed=False,phase_a=0,actual_phase_b_steps=0,phase_b_target=2000,
                early_time_cap_triggered=False,frozen=original,threshold=.25,one_step=0,
                batch_a=16,batch_b=64,precision='nf4' if nf4 else 'bf16',salient_min=.75,
                required={'nll_drop_or_salient_min':.25,'pairwise_z_cos_exclusive_max':.70,
                          'rouge_l_min':.25,'split_leaf_cos_min':.75,'better_than_once':True,'route_top2_min':.60,'length_mae_max':10.})
    history = []

    def verify(tag):
        actual = dlm.digest()
        save(run/f'frozen_{tag}.json',dict(initial=original,current=actual))
        if actual!=original:
            raise RuntimeError('Frozen backbone parameters changed')

    def snapshot(name):
        tmp = run/(name+'.tmp')
        torch.save(dict(net=net.state_dict(),enc_lora=dlm.enc_lora.state_dict()),tmp)
        tmp.replace(run/name)

    def record():
        gate['elapsed_s'] = time.monotonic()-start
        save(run/'training_gate.json',gate)

    def stop(reason):
        gate['reason'] = reason
        record()
        raise RuntimeError(reason+' '+str(gate))

    if len(flat)<4096:
        stop('Insufficient MSC training blocks')
    gate.update(reuse_phase_a(run,dlm,net,original),phase_a_reused=True,phase_a_local_steps=0)
    record()
    print('Phase A verified and frozen',gate,flush=True)
    phase,total,warmup = 'B',2000,150
    params = freeze_phase(net,dlm,phase)
    locked = frozen_digest(net.leaf,dlm.enc_lora)
    cached,groups,zs,ss = precompute(dlm,net,train_groups,info)
    groups = [g for g in groups if len(g)>=8]
    spectrum = fit_subspace(net,zs)
    save(run/'subspace.json',spectrum)
    print(spectrum,flush=True)
    tree = [p for m in (net.merge,net.split,net.once) for p in m.parameters()]
    heads = list(net.route_head.parameters())
    groups_lr = [dict(params=tree,base_lr=5e-5),dict(params=heads,base_lr=2e-4),
                 dict(params=list(net.macro_head.parameters()),base_lr=2e-5),
                 dict(params=list(net.length_head.parameters()),base_lr=1e-3)]
    optimizer = torch.optim.AdamW(groups_lr,fused=True)
    for step in range(1,total+1):
        if time.monotonic()-start>=28800:
            snapshot('incomplete_phase'+phase+'.pt')
            gate['early_time_cap_triggered']=True
            stop(f'Time limit reached before required {total} steps')
        factor = min(step/warmup,1.)*(.5+.5*math.cos(math.pi*max(0,step-warmup)/(total-warmup)))
        for group in optimizer.param_groups:
            group['lr']=group['base_lr']*factor
        optimizer.zero_grad(set_to_none=True)
        stats = {}
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ids = [i for g in random.sample(groups,8) for i in sorted(random.sample(g,8))]
            loss = tree_loss(dlm,net,zs[ids].to(dlm.device,dtype=torch.float32),
                             ss[ids].to(dlm.device),[cached[i] for i in ids],info,idf,stats,decode=step%4==0)
        loss.backward()
        if step==1:
            gradients = {'route':net.route_head.leaf_proj[-1].weight}
            gradients.update(length=net.length_head.mlp[-1].weight,merge=net.merge.fuse[-1].weight,once=net.once.steps[0].out.weight)
            gradients.update({f'split_{i}':m.out.weight for i,m in enumerate(net.split.steps)})
            gradients.update({f'band_{i}':m[-1].weight for i,m in enumerate(net.route_head.proto_proj)})
            norms = {k:p.grad.norm().item() if p.grad is not None else 0. for k,p in gradients.items()}
            save(run/f'gradients_{phase}.json',norms)
            if not all(norms.values()):
                stop('Missing gradient '+str(norms))
        if step==4:
            grad = net.macro_head.mlp[-1].weight.grad
            if grad is None or grad.norm().item()==0.:
                stop('Missing macro gradient')
            gate['macro_gradient_norm'] = grad.norm().item()
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        gate['actual_phase_b_steps']=gate['one_step']=step
        if step%25==0 or step%100==4 or step==1:
            history.append(dict(phase=phase,step=step,loss=loss.item(),grad_norm=norm.item(),
                                **{k:float(stats[k]) if k in stats else None
                                   for k in ('gate','chat','div','route','latent','control','macro','length')},
                                gate_scale=net.leaf.gate_scale.item(),gate_bias=net.leaf.gate_bias.item(),
                                elapsed_s=time.monotonic()-start))
            table(run/'training.csv',history)
            record()
            print(history[-1],flush=True)
        if step%500==0 and step<total:
            snapshot('latest.pt')
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    verify(phase)
    snapshot('phase'+phase+'.pt')
    gate['phase_b_freeze_verified'] = frozen_digest(net.leaf,dlm.enc_lora)==locked
    if not gate['phase_b_freeze_verified']:
        stop('Frozen Phase A weights changed')
    metrics = validate_tree(dlm,net,valid_groups,info)
    metrics.update(validate_canvas(run,dlm,net,valid,info))
    table(run/'validation.csv',[metrics])
    audit_split(run,dlm,net,info,'msc_valid')
    save(run/'tree_validation.json',metrics)
    gate.update(metrics)
    gate['phase_b_pass']=phase_b_pass(gate)
    if not gate['phase_b_pass']:
        stop('Phase B quality gate failed. No LoCoMo evaluation.')
    gate.update(passed=True,phase_b=2000)
    record()
