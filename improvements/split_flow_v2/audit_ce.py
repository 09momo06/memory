from sonar_loss import *
dev='cpu'
loss=FrozenSonarTokenLoss(dev)
tok=NllbTokenizer.from_pretrained(loss.path,src_lang='eng_Latn',local_files_only=True)
sentences=read(DATA/'valid_sents.json')[:32]
ids=tok(sentences,padding=True,return_tensors='pt').input_ids.to(dev)
x=torch.tensor(np.load(DATA/'valid_emb.npy',mmap_mode='r')[:32],device=dev)
with torch.no_grad():
    inp=F.pad(ids[:,:-1],(1,0),value=2)
    out=loss.model.model(encoder_outputs=BaseModelOutput(last_hidden_state=x.bfloat16()[:,None]),decoder_input_ids=inp,use_cache=False).last_hidden_state
    logits=loss.model.lm_head(out).float()
    ce=F.cross_entropy(logits.transpose(1,2),ids,reduction='none')
    mask=(ids!=1)&(ids!=256047)
    w=loss.weight[ids]
    info=torch.tensor(np.load(RUN/'token_count.npy'))
    info=(-torch.log(info/info.sum())).clamp(1.5,12)
    for k in [mask.float(),w,info[ids]*mask,torch.where(torch.arange(ids.shape[1])[None,:]==1,info[ids],w)]:
        print('corpus CE',float((k*ce).sum()/k.sum()),'sentence mean',float(((k*ce).sum(1)/k.sum(1)).mean()))
    for i in range(32):
        j=ce[i].masked_fill(~mask[i],0).argmax().item()
        print(i,sentences[i][:60],float(((w*ce).sum(1)/w.sum(1))[i]),tok.convert_ids_to_tokens(int(ids[i,j])),tok.convert_ids_to_tokens(int(logits[i,j].argmax())),ce[i,j].item())
