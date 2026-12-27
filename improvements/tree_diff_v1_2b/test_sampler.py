"""Independent, CPU-only trajectory test against analytic affine endpoint functions."""
from unittest.mock import patch
import torch
from model_flow_diff import BlindDecoder
from common import write

class Stub:
    def draft(self,root,d):
        x=root.repeat_interleave(2**d,0)
        return x,x,x

class Endpoint:
    flow=True
    def __init__(self):self.times=[]
    def __call__(self,x,s,paths,d):
        self.times.append(float(s[0]))
        return .25*x+2*s[:,None,None]+1

def check():
    root=torch.zeros(1,4,1024)
    traces={}
    for k in (1,5,10,20,50):
        model=Endpoint()
        eta=.15
        dec=BlindDecoder(Stub(),model,{'2':.6},0.,eta,k)
        with patch('model_flow_diff.root_gradient',side_effect=lambda _base,z,_r,_d:torch.ones_like(z)) as grad:
            result=dec.expand(root,2)
        assert len(model.times)==2*k-1 and grad.call_count==k
        expected=0.
        for i in range(k):
            t=i/k
            f=expected*.25+2*t+1
            if i+1==k:
                expected=f
            else:
                mid=expected+(f-expected)/(k-i)
                end=.25*mid+2*(i+1)/k+1
                expected+=(mid-expected+(end-mid)/max(k-i-1,.05*k))*.5
            expected-=eta/k
        assert (result-expected).abs().max()<2e-6
        traces[k]=dict(evaluations=len(model.times),dps_steps=grad.call_count,max_error=float((result-expected).abs().max()))
    write('solver_tests.json',traces)
    print(traces)
if __name__=='__main__':check()
