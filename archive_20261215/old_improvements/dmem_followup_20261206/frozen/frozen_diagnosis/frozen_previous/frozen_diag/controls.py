"""Prepare (do not train) next-round objective controls with frozen common schedules."""
import numpy as np
import torch
from .util import write,jsonl,tensor_sha
from .legacy.data import Corpus
from .legacy.models import build


def prepare(ctx,out,initial_hash):
    out.mkdir()
    corpus=Corpus(ctx.data,'train');base_rng=np.random.default_rng(8173);text_rng=np.random.default_rng(4501)
    plan=[]
    for update in range(1,501):
        controlled=bool(base_rng.random()<.25);n=8 if controlled else len(corpus.groups)
        ids=base_rng.integers(n,size=4).tolist()
        plan.append(dict(update=update,source='controlled_train' if controlled else 'natural_train',root_group_indices=ids,text_position_order=text_rng.permutation(256).tolist(),vector_sentences=256,CE_positions_for_text_variants=256))
    jsonl(out/'shared_batch_plan.jsonl',plan)
    c=dict(width=256,layers=4,steps=1,context=True);hashes={}
    for name in ('A2-V','A2-ordinaryCE','A2-criticalCE'):
        torch.manual_seed(0);m=build('A2-V',c);hashes[name]=tensor_sha(m);del m
    assert len(set(hashes.values()))==1 and next(iter(hashes.values()))==initial_hash
    write(out/'shared_initialization.json',dict(seed=0,tensor_sha256=initial_hash,per_variant_hashes=hashes,constructor=c,method='regenerate once from frozen code and seed, then load exact same state for all three; no initialization weights included in bundle'))
    common=dict(schema='a2_objective_controls_v1',status='PREPARED_NOT_EXECUTED',model=c,seed=0,initialization_manifest='shared_initialization.json',base_batch_plan='shared_batch_plan.jsonl',max_updates=500,require_exact_shared_update_count=True,early_stopping=False,optimizer='AdamW',learning_rate=.0002,vector_loss='missing smooth-L1 + raw SONAR MSE + cosine',gamma=1.,PCA='existing fixed PCA; hash in diagnostic inputs',layout=[128,128,256,512],root_format='actual FP16 serialization/reload',batch_roots=4,batch_sentences=256,CE_microbatch=8,CE_sentences_per_text_update=256,CE_gradient='global weighted denominator; exact accumulated decoder-input VJP',text_rng_seed=4501,base_rng_seed=8173,controlled_update_probability=.25,natural_control_oversampling_note='retain source mixture to isolate objective; intentional controlled per-position oversampling must be reported',evaluation='same frozen valid IDs for all variants; test only after selection; independent new natural holdout still absent',if_budget_or_error_prevents_500='mark comparison INCOMPLETE; never compare unequal update counts as matched',training_started=False)
    for name,policy,weight in [('A2-V','none',0.),('A2-ordinaryCE','ordinary',.05),('A2-criticalCE','critical',.05)]:
        write(out/f'{name}.json',dict(common,method=name,CE_policy=policy,text_loss_weight=weight))
    (out/'README.md').write_text('这些是下一轮对照配置和已冻结批次计划，本轮未执行。三者从同一份初始化开始、读取同一份基础根批次、各运行500更新；普通CE与关键CE使用同一文本顺序并覆盖每批全部256句，8句仅作为显存microbatch。文本随机数生成器独立，不改变基础批次。这里的配置schema用于下一轮训练适配器，不是本轮overfit入口的参数文件。\n')
    return dict(variants=3,updates_each=500,initial_tensor_hash=initial_hash,base_schedule_shared=True,text_rng_independent=True,training_started=False)
