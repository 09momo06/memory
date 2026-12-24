import tempfile,unittest,json
from pathlib import Path
import torch
from improvements.dmem_v3.models import build
from improvements.dmem_v3.codecs import mask
from improvements.dmem_v3.checkpoint import save,load
from improvements.dmem_v3.train import validate
from improvements.dmem_v3.io import read
class Checkpoint(unittest.TestCase):
    def test_resume_and_tiny_fit(self):
        torch.manual_seed(17);c=dict(width=16,layers=1,steps=1,context=True)
        m=build('A1-V',c);opt=torch.optim.AdamW(m.parameters(),lr=.01)
        x=torch.randn(1,64,1024)*mask();target=x+torch.randn_like(x)*(~mask())
        before=float((m(x,mask())-target).square().mean())
        for i in range(12):
            opt.zero_grad();loss=(m(x,mask())-target).square().mean();loss.backward();opt.step()
        self.assertLess(float((m(x,mask())-target).square().mean()),before)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.pt';save(p,m,opt,12,c,{'test':'same'},.1)
            other=build('A1-V',c);o=torch.optim.AdamW(other.parameters(),lr=.01)
            ck=load(p,other,o,c,{'test':'same'},'cpu')
            torch.testing.assert_close(m(x,mask()),other(x,mask()))
            with self.assertRaises(ValueError):load(p,other,o,c,{'test':'different'},'cpu')
            for a,b in [(m,opt),(other,o)]:
                b.zero_grad();loss=(a(x,mask())-target).square().mean();loss.backward();b.step()
            torch.testing.assert_close(m(x,mask()),other(x,mask()))
    def test_budget_and_unknown_fields(self):
        root=Path(__file__).resolve().parents[1]
        for f,stage in [('vector_pilot','vector-pilot'),('text_pilot','text-pilot'),('codec_pilot','codec-pilot')]:
            c=read(root/'configs'/f'{f}.json');validate(c,stage)
            for invalid in (dict(c,max_updates=2001),dict(c,unknown=1),dict(c,max_gpu_seconds=1801),dict(c,init_checkpoint='old.pt'),dict(c,context='false'),dict(c,gamma=float('nan')),dict(c,resume_checkpoints={'unknown':'old.pt'})):
                with self.assertRaises(ValueError):validate(invalid,stage)
    def test_resume_operational_path_does_not_change_model_config(self):
        c=dict(width=16,layers=1,steps=1,context=True,resume_checkpoints={})
        m=build('A1-V',c);opt=torch.optim.AdamW(m.parameters())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'resume.pt';save(p,m,opt,0,c,{'data':'a'},0.)
            load(p,m,opt,dict(c,resume_checkpoints={'A1-V':str(p)}),{'data':'a'},'cpu')
    def test_cumulative_config_limit(self):
        from improvements.dmem_v3.train import budget_plan,config_key
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            for file,stage in [('vector_pilot','vector-pilot'),('text_pilot','text-pilot'),('codec_pilot','codec-pilot')]:
                c=read(root/'configs'/f'{file}.json');p=run/stage/'attempt';p.mkdir(parents=True)
                (p/'resolved_config.json').write_text(json.dumps({'config':c}))
            c=read(root/'configs/text_pilot.json');budget_plan(run,c)
            with self.assertRaises(ValueError):budget_plan(run,dict(c,seed=1))
            self.assertEqual(config_key('A2-T',c),config_key('A2-T',dict(c,resume_checkpoints={'A2-T':'resume.pt'})))
