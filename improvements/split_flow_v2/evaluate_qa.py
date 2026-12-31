from common import *
from reader_protocol import score,SYSTEM_PROMPT,USER_PROMPT
from protocol import questions
from copy import deepcopy
from transformers import AutoModelForCausalLM,AutoTokenizer
import torch
import hashlib

def rows():
    questions_all=questions(False)
    for file in sorted((RUN/'evaluation').glob('*.jsonl')):
        with file.open() as f:
            for line in f:
                row=json.loads(line)
                q=questions_all[row['qi']]
                yield row,q

def prompt(row,q):
    return USER_PROMPT.format(memory=row['memory'],question=q['question'])

def digest(p):
    return hashlib.sha256(p.encode()).hexdigest()

@torch.inference_mode()
def run():
    assert (RUN/'retrieval_done.json').is_file()
    path='/mnt/disk1/hf_models/Llama-3.1-8B-Instruct'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    tok.padding_side='left'
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    dest=RUN/'answers.jsonl'
    known={}
    if dest.exists():
        with dest.open() as f:
            for line in f:
                key,ans=json.loads(line)
                known[key]=ans
    with (PREV/"answers.jsonl").open() as f:
        for line in f:
            key,ans=json.loads(line)
            known.setdefault(key,ans)
    previous=set(known)
    used=set()
    tasks={}
    n=0
    for row,q in rows():
        n+=1
        p=prompt(row,q)
        h=digest(p)
        used.add(h)
        if h not in known: tasks[h]=p
    assert n==1974*54,n
    print('rows',n,'unique remaining',len(tasks))
    if tasks:
        dev=select_gpu('qa')
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0}).eval().requires_grad_(False)
        generation=deepcopy(model.generation_config)
        generation.do_sample=False
        generation.temperature=0.
        generation.top_k=None
        generation.top_p=None
        generation.max_new_tokens=32
        generation.num_beams=1
        generation.pad_token_id=tok.pad_token_id
        jobs=sorted(tasks,key=lambda i:len(tasks[i]))
        i=0
        with dest.open('a') as f:
            while i<len(jobs):
                keys=jobs[i:i+32]
                prompts=[tok.apply_chat_template([dict(role='system',content=SYSTEM_PROMPT),dict(role='user',content=tasks[h])],tokenize=False,add_generation_prompt=True) for h in keys]
                x=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to(dev)
                tokens=model.generate(**x,generation_config=generation)
                answers=tok.batch_decode(tokens[:,x.input_ids.size(1):],skip_special_tokens=True)
                for h,a in zip(keys,answers,strict=True):
                    known[h]=a.strip()
                    print(json.dumps([h,a.strip()]),file=f)
                f.flush()
                i+=len(keys)
                if i%640==0 or i==len(jobs): print(time.ctime(),i,len(jobs))
        del model
        torch.cuda.empty_cache()
    with (RUN/'per_query_predictions.jsonl').open('w') as f:
        for row,q in rows():
            a=known[digest(prompt(row,q))]
            row.update(qid=q['qa_id'],category=q['category'],question=q['question'],answer=q.get('answer'),prediction=a,
                       **score(a,q.get('answer'),q['category']))
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
    write('qa_done.json',dict(rows=n,unique_prompts=len(used),identical_reference_prompts=len(used&previous),reader=path))
if __name__=='__main__': run()
