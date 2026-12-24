import torch
from torch import nn
from .codecs import fp16_ste,mask

class Restorer(nn.Module):
    def __init__(self,kind='A2',width=256,layers=4,steps=1,context=True):
        super().__init__();self.kind=kind;self.steps=steps;self.context=context
        self.inp=nn.Linear(2048,width);self.pos=nn.Parameter(torch.randn(1,64,width)*.01)
        self.time=nn.Embedding(9,width)
        if kind=='A1':self.core=nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Linear(4*width,width),nn.GELU())
        else:self.core=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,8,4*width,dropout=0.,batch_first=True,norm_first=True),layers,enable_nested_tensor=False)
        self.out=nn.Linear(width,1024);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,root,observed,return_states=False):
        x=root;states=[]
        for i in range(self.steps):
            h=self.inp(torch.cat([x,observed.expand_as(x).float()],-1))
            if self.kind!='A1':h=h+self.pos
            h=h+self.time.weight[i]
            if self.kind!='A1' and not self.context:
                h=self.core(h.reshape(-1,1,h.shape[-1])).reshape(h.shape)
            else:h=self.core(h)
            prediction=x+self.out(h)
            x=torch.where(observed,root,prediction);states.append(x)
        return (x,states) if return_states else x

class LearnedNested(nn.Module):
    def __init__(self,width=256,layers=4,steps=1,context=True):
        super().__init__();self.encoder=nn.Linear(1024,1024)
        with torch.no_grad():self.encoder.weight.copy_(torch.eye(1024));self.encoder.bias.zero_()
        self.decoder=Restorer('A2',width,layers,steps,context)
        self.output=nn.Linear(1024,1024)
        with torch.no_grad():self.output.weight.copy_(torch.eye(1024));self.output.bias.zero_()
    def encode(self,u):return self.encoder(u)
    def decode(self,root,observed):return self.output(self.decoder(root,observed))
    def forward(self,u,observed):
        z=self.encode(u);root=torch.where(observed,fp16_ste(z),0.)
        return self.decode(root,observed)

class JointCodec(nn.Module):
    def __init__(self,width=256,layers=4,steps=1,context=True):
        super().__init__();self.inp=nn.Linear(1024,width);self.pos=nn.Parameter(torch.randn(1,64,width)*.01)
        self.latent=nn.Parameter(torch.randn(1,32,width)*.01);self.query=nn.Parameter(torch.randn(1,64,width)*.01)
        self.enc=nn.TransformerDecoder(nn.TransformerDecoderLayer(width,8,4*width,dropout=0.,batch_first=True,norm_first=True),layers)
        self.to_latent=nn.Linear(width,512);self.from_latent=nn.Linear(512,width)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(width,8,4*width,dropout=0.,batch_first=True,norm_first=True),layers)
        self.out=nn.Linear(width,1024)
    def encode(self,u):return self.to_latent(self.enc(self.latent.expand(len(u),-1,-1),self.inp(u)+self.pos))
    def decode(self,z,observed=None):return self.out(self.dec(self.query.expand(len(z),-1,-1),self.from_latent(z)))
    def forward(self,u,observed=None):return self.decode(fp16_ste(self.encode(u)))

def build(method,c):
    args={k:c[k] for k in ('width','layers','steps','context')}
    if method.startswith('B1'):return LearnedNested(**args)
    if method.startswith('B2'):return JointCodec(**args)
    args['steps']=c['steps'] if method.startswith('A3') else 1
    return Restorer(kind=method[:2],**args)
