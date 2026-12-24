"""CPU-only regression tests. No checkpoint, dataset or remote calls."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import weakref
from types import SimpleNamespace
import torch
from torch import nn
from improvements.dlm_tree_v1.models import modules
from improvements.dlm_tree_v1.tree_algo import build, navigate, incremental_insert, Shape, Root, children, pairs
from improvements.dlm_tree_v1.filter_chunk import chunks
from improvements.dlm_tree_v1.dlm_backbone import Backbone, salience_weights
from improvements.dlm_tree_v1.train import chat_loss, phase_a_pass, phase_b_pass, freeze_phase, phase_a, tree_loss, encode, pairwise


class MockDLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(1050, 64)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0., batch_first=True), 2, enable_nested_tensor=False)
        self.out = nn.Linear(64, 128)
        self.q_proj = nn.Linear(64,64)
        self.k_proj = nn.Linear(64,64)
        self.ff_proj = nn.Linear(64,64)
        self.up_proj = nn.Linear(64,64)
        self.v_proj = nn.Linear(64,64)
        self.attn_out = nn.Linear(64,64)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.out

    def set_output_embeddings(self, head):
        self.out = head

    def forward(self, inputs_embeds, attention_mask, **kw):
        x = self.attn_out(self.q_proj(inputs_embeds)+self.v_proj(inputs_embeds)+self.k_proj(inputs_embeds))
        x = x + self.ff_proj(x)*self.up_proj(x)
        h = self.encoder(x, src_key_padding_mask=~attention_mask.bool())
        return SimpleNamespace(logits=self.out(h))


class Tokenizer:
    bos_token_id = 130
    all_special_ids = [0,125,126,127]

    def __len__(self):
        return 128

    def encode(self, text, **kw):
        return ([self.bos_token_id] if text.startswith('<|startoftext|>') else []) + [1+ord(c)%125 for c in text]

    def __call__(self, texts, max_length=192, **kw):
        rows = [self.encode(t)[:max_length] for t in texts]
        if kw.get('padding') is False:
            return SimpleNamespace(input_ids=rows)
        ids = nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows],batch_first=True)
        return SimpleNamespace(input_ids=ids, attention_mask=ids!=0)

    def decode(self, row, **kw):
        if len(row)==1 and row[0] in range(110,117):
            return ['抱歉',' SoRry','apolog','cannot',"can't",'unable','—'][row[0]-110]
        return ''.join('[MASK]' if i == 127 else chr(65+i%26) for i in row)


class EnvironmentProtection(unittest.TestCase):
    def test_migrated_environment(self):
        from improvements.dlm_tree_v1 import run
        with TemporaryDirectory() as folder, patch.object(run, 'ROOT', Path(folder)):
            run.check_old(run.ROOT, initial=True)
            run.check_old(run.ROOT)
            (run.ROOT / '.conda/envs/dmem').mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, 'Original environment changed'):
                run.check_old(run.ROOT)

    def test_old_environment_changes(self):
        from improvements.dlm_tree_v1 import run
        with TemporaryDirectory() as folder, patch.object(run, 'ROOT', Path(folder)):
            old = run.ROOT / '.conda/envs/dmem'
            old.mkdir(parents=True)
            (old / 'version').write_text('1')
            run.check_old(run.ROOT, initial=True)
            run.check_old(run.ROOT)
            (old / 'version').write_text('2')
            with self.assertRaisesRegex(RuntimeError, 'Original environment changed'):
                run.check_old(run.ROOT)
            old.rename(old.with_name('moved'))
            with self.assertRaisesRegex(RuntimeError, 'Original environment changed'):
                run.check_old(run.ROOT)


class Smoke(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.d = Backbone(MockDLM(), Tokenizer(), 127, pad_id=0,eot=126)
        self.d.attach_lora([self.d.body])
        self.net = modules(64, self.d.norm, self.d.emb, width=32)

    def test_probe(self):
        from pathlib import Path
        from unittest.mock import patch
        from improvements.dlm_tree_v1 import dlm_backbone
        with patch.object(dlm_backbone,'save') as save:
            dlm_backbone.probe(Path('.'),self.d)
            self.assertGreater(save.call_args.args[1]['right_context_l2'],0.)

    def test_filter(self):
        fact = 'B: Wow! I adopted a cat.'
        number = 'A: Wow! 42.'
        long_fact = 'B: ' + 'cat ' * 12
        records = [(0, 1, 'day 1', 0, 'A: Oh wow!'), (0, 1, 'day 1', 1, fact),
                   (0, 1, 'day 1', 2, number), (0, 1, 'day 1', 3, long_fact),
                   (0, 1, 'day 1', 4, long_fact), (0, 1, 'day 2', 5, 'B: I moved.'),
                   (0, 2, 'day 2', 6, 'A: I unpacked.'), (0, 2, 'day 2', 7, 'B: ok')]
        blocks = chunks(records, Tokenizer(), {}, 1.)
        self.assertEqual([x['ids'] for x in blocks], [[1, 2, 3], [4], [5], [6]])
        self.assertEqual(blocks[0]['text'], '\n'.join((fact, number, long_fact)))
        self.assertEqual([(x['session'], x['date']) for x in blocks],
                         [(1, 'day 1'), (1, 'day 1'), (1, 'day 2'), (2, 'day 2')])
        self.assertTrue(all(len(Tokenizer().encode(x['text'])) <= 96 for x in blocks))

    def test_salience_gate(self):
        leaf = self.net.leaf
        self.assertEqual(leaf.gate_scale.ndim, 0)
        self.assertEqual(leaf.gate_bias.ndim, 0)
        self.assertAlmostEqual(leaf.gate_scale.item(), 1.5)
        self.assertAlmostEqual(leaf.gate_bias.item(), -0.3)
        hidden = torch.randint(1,120,(2,4))
        info = torch.tensor([[0., 2., 4., 99.], [3., 99., 99., 99.]])
        pad = torch.tensor([[False, False, False, True], [False, True, True, True]])
        z, gate = leaf(self.d, hidden, info, pad, return_gate=True)
        standardized = torch.tensor([-2., 0., 2.]) / ((8 / 3) ** .5 + 1e-5)
        torch.testing.assert_close(gate[0, :3], torch.sigmoid(1.5 * standardized - .3))
        torch.testing.assert_close(gate[1, 0], torch.sigmoid(torch.tensor(-.3)))
        torch.testing.assert_close(gate[pad], torch.zeros_like(gate[pad]))
        changed_z, changed_gate = leaf(self.d, hidden.masked_fill(pad, 125),
                                       info.masked_fill(pad, -100.), pad, return_gate=True)
        torch.testing.assert_close(changed_z, z)
        torch.testing.assert_close(changed_gate, gate)
        torch.testing.assert_close(leaf(self.d, hidden, info, pad), z)
        attention_grads = torch.autograd.grad(z[0, 0, 0], (leaf.gate_scale, leaf.gate_bias))
        for grad in attention_grads:
            self.assertTrue(torch.isfinite(grad))
            self.assertGreater(grad.abs().item(), 0.)

    def test_chitchat_consistency_gradient(self):
        leaf = self.net.leaf
        hidden = torch.randint(1,120,(2,3))
        info = torch.tensor([[0., 2., 4.], [1., 3., 0.]])
        pad = torch.zeros(2, 3, dtype=torch.bool)
        noisy_hidden = torch.cat([hidden, torch.randint(1,120,(2,2))], dim=1)
        clean = leaf(self.d, hidden, info, pad)
        noisy = leaf(self.d, noisy_hidden, torch.cat([info, torch.zeros(2, 2)], dim=1),
                     torch.zeros(2, 5, dtype=torch.bool))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = chat_loss(self.net.route_head, clean, noisy)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.)
        clean.retain_grad()
        noisy.retain_grad()
        loss.backward()
        self.assertIsNone(clean.grad)
        for grad in (noisy.grad, leaf.gate_scale.grad, leaf.gate_bias.grad, self.net.route_head.leaf_proj[-1].weight.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_diffusion_salience_weights(self):
        info = torch.tensor([[0., 2., 4., 99.], [0., 6., 3., 9.], [0., 0., 0., 0.]])
        pad = torch.tensor([[False, False, False, True], [False] * 4, [False] * 4])
        mask = torch.tensor([[True, True, True, False], [True, True, False, False], [True] * 4])
        normalized, raw, weights = salience_weights(info, pad, mask)
        torch.testing.assert_close(normalized[~pad], torch.tensor([
            0., .5, 1., 0., 2 / 3, 1 / 3, 1., 0., 0., 0., 0.,
        ]))
        torch.testing.assert_close(raw[~pad], .05 + 1.95 * normalized[~pad].pow(1.5))
        torch.testing.assert_close(raw[0, 2] / raw[0, 0], torch.tensor(40.))
        self.assertTrue(torch.isfinite(weights).all())
        for row, masked, raw_row in zip(weights, mask, raw):
            torch.testing.assert_close(row[masked], raw_row[masked] / (raw_row[masked].mean() + 1e-6))

    def test_gradient(self):
        d, net = self.d, self.net
        ids = torch.randint(1,126,(4,15))
        pad = ids == 0
        info = torch.rand_like(ids, dtype=torch.float32)
        z = net.leaf(d, ids, info, pad)
        self.assertEqual(z.shape, (4,24,64))
        self.assertTrue(torch.allclose(z.norm(dim=-1), torch.full((4,24),d.norm), atol=1e-3))
        root = net.merge(*z.chunk(2))
        self.assertEqual(root.shape,(2,24,64))
        restored = torch.cat(net.split(root))
        self.assertEqual(z.shape,restored.shape)
        loss = d.loss(restored,ids,pad,info)
        loss.backward()
        for module in [net.leaf,net.merge,net.split]:
            g = sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None)
            self.assertTrue(torch.isfinite(g) and g>0)
        self.assertFalse(any(p.grad is not None for p in d.parameters()))
        self.assertEqual(net.once(root,1)[0].shape,root.shape)
        trace = d.recall(restored[:1], length=16)[0]
        self.assertEqual([s.count('_') for s in trace[:4]], [14,12,10,8])
        self.assertNotIn('_',trace[-1])

    def test_storage(self):
        self.assertEqual(next(pairs(torch.eye(3)[[0,1,0]][:,None,:].expand(-1,2,-1))),(0,2))
        nodes = [Root(Shape(i,i,i),torch.randn(1,24,64)) for i in reversed(range(17))]
        refs = [weakref.ref(x.z) for x in nodes]
        roots = build(nodes,self.net)
        self.assertEqual(len(roots),3)
        self.assertFalse(nodes)
        # An unmatched singleton can be promoted as a root.
        self.assertTrue(all(ref() is None or any(ref() is r.z for r in roots) for ref in refs))
        def recover(node):
            if not node.meta.kids:
                self.assertEqual(tuple(node.z.shape),(1,24,64))
                return [node.meta.key]
            a,b = children(node,self.net)
            self.assertLessEqual(a.meta.lo,b.meta.lo)
            return recover(a)+recover(b)
        self.assertEqual(sorted(i for root in roots for i in recover(root)),list(range(17)))
        hits = navigate(roots,torch.randn(64),self.net)
        self.assertEqual(len(hits),2)
        self.assertTrue(all(not state[0].meta.kids for state in hits))

    def test_joint_loss(self):
        d,net = self.d,self.net
        info = torch.rand(128)
        texts = [f'Ada: took train {i}' for i in range(64)]
        baseline = d.digest()
        freeze_phase(net,d,'A')
        loss = phase_a(d,net,texts[:16],info,['oh wow','hi there'],{})
        loss.backward()
        for param in (d.enc_lora[0][1].weight,net.leaf.mem_queries,net.leaf.null_emb,net.leaf.proj[-1].weight,
                      net.route_head.leaf_proj[-1].weight):
            self.assertGreater(param.grad.norm().item(),0.)
        self.assertEqual(d.digest(),baseline)
        net.zero_grad(set_to_none=True)
        d.zero_grad(set_to_none=True)
        freeze_phase(net,d,'B')
        z,sem = encode(d,net,texts,info)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            loss = tree_loss(d,net,z,sem,texts,info,{}, {})
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in net.route_head.parameters()))
        for m in (net.route_head,net.merge,net.split,net.once,net.macro_head):
            self.assertGreater(sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None),0.)
        for m in (net.leaf,d.enc_lora):
            self.assertFalse(m.training)
            self.assertFalse(any(p.requires_grad or p.grad is not None for p in m.parameters()))

    def test_lora_and_targets(self):
        d=self.d
        ids,pad=d.batch_targets(['short','a'*125])
        self.assertEqual(ids.shape,(2,96))
        self.assertTrue(((ids==d.eot).sum(1)==1).all())
        self.assertTrue((ids[pad]==0).all())
        x=d.semantic(['short'])
        self.assertTrue(all(torch.count_nonzero(a[1].weight)==0 for a in d.enc_lora))
        slots=torch.randn(2,24,64)
        h=d.conditioned(slots,ids,pad,~pad)
        d.enc_lora[0][1].weight.fill_(.25)
        d.set_enc(True)
        torch.testing.assert_close(d.semantic(['short']),x)
        self.assertFalse(d.enc_enabled)
        torch.testing.assert_close(h,d.conditioned(slots,ids,pad,~pad))
        self.assertEqual(d.render([1,127,126,2]),'B_')
        self.assertEqual(self.net.merge.space.mu_z.shape,(1,24,64))
        self.assertIs(self.net.split.space,self.net.merge.space)
        torch.testing.assert_close(self.net.leaf.mem_queries[0],d.emb.weight[1000:1024])
        self.assertTrue(torch.count_nonzero(self.net.leaf.proj[-1].weight)==0)
        self.assertTrue(torch.count_nonzero(self.net.leaf.proj[-1].bias)==0)
        self.assertEqual(len(d.enc_lora),6)
        self.assertEqual(d.enc_lora[0][0].out_features,64)
        r=self.net.route_head(torch.randn(4,24,64))
        torch.testing.assert_close(r.norm(dim=-1),torch.ones(4,9))

    def test_curriculum_and_clean_confidence(self):
        d=self.d
        pad=torch.zeros(10000,5,dtype=torch.bool)
        pad[:,-1]=True
        mask,t=d.corruption(pad)
        self.assertFalse(mask[pad].any())
        self.assertTrue((mask[t[:,0]==1,:4]).all())
        self.assertAlmostEqual((t==1).float().mean().item(),.45,delta=.02)
        self.assertAlmostEqual((t<.625).float().mean().item(),.275,delta=.02)
        _,raw,_=salience_weights(torch.zeros_like(t),pad[:,:1],mask[:,:1],~pad[:,:1])
        self.assertTrue((raw==.5).all())
        def blocked(m,inputs,out):
            out.zero_()
            out[:,[0,127]]=500.
            out[:,126]=100.
            out[:,1]=50.
            return out
        hook=d.head.register_forward_hook(blocked)
        trace=d.recall(torch.randn(1,24,64),steps=8,length=16)[0]
        self.assertEqual(trace[3].count('B'),8)
        self.assertNotIn('_',trace[-1])
        self.assertEqual(d.recall(torch.randn(1,24,64),steps=1,length=16)[0],[''])
        hook.remove()

    def test_bos_and_encoder_switch(self):
        from improvements.dlm_tree_v1.dlm_backbone import PRE,PROMPT
        d=self.d
        seen=[]
        def capture(module,args,kwargs):
            seen.append((d.enc_enabled,kwargs['inputs_embeds'].detach(),kwargs['attention_mask']))
        hook=d.body.register_forward_pre_hook(capture,with_kwargs=True)
        texts=['hi','long text']
        ids,pad=d.batch(texts)
        info=torch.rand_like(ids,dtype=torch.float)
        z,g=self.net.leaf(d,ids,info,pad,True)
        self.assertFalse(d.enc_enabled)
        d.set_enc(True)
        d.conditioned(z,ids,pad,~pad)
        d.semantic(texts)
        hook.remove()
        self.assertEqual([r[0] for r in seen],[True,False,False])
        enc,att=seen[0][1:]
        torch.testing.assert_close(enc[:,0],d.emb.weight[130].expand(2,-1))
        torch.testing.assert_close(enc[:,1:-24],g[...,None]*d.emb(ids)+(1-g[...,None])*self.net.leaf.null_emb)
        self.assertTrue(att[:,0].all() and att[:,-24:].all())
        self.assertTrue(torch.equal(att[:,1:-24].bool(),~pad))
        pre,post=[d.emb(torch.tensor(d.tok.encode(x))) for x in (PRE,PROMPT)]
        dec=seen[1][1]
        torch.testing.assert_close(dec[:,:len(pre)],pre.expand(2,-1,-1))
        torch.testing.assert_close(dec[:,len(pre):len(pre)+24],z)
        torch.testing.assert_close(dec[:,len(pre)+24:-ids.size(1)],post.expand(2,-1,-1))

    def test_checkpoint_replays_enc_mode(self):
        from improvements.dlm_tree_v1.dlm_backbone import configure_checkpointing
        d=self.d
        events=[]
        inner=SimpleNamespace(set_activation_checkpointing=lambda mode: events.append(mode))
        configure_checkpointing(d,inner,SimpleNamespace(whole_layer='outer'))
        self.assertEqual(events,[None])
        self.assertEqual(inner.activation_checkpointing_strategy,'outer')
        def block(x):
            events.append(d.enc_enabled)
            return x.sin()
        x=torch.randn(4,requires_grad=True)
        with d.encoding(True):
            y=inner._activation_checkpoint_fn(block,x)
        out=inner._activation_checkpoint_fn(block,y)
        out.sum().backward()
        self.assertEqual(events,[None,True,False,False,True])
        self.assertFalse(d.enc_enabled)

    def test_block_schedule_and_neighbors(self):
        d=self.d
        def force_token(m,inputs,out):
            out.zero_()
            out[:,1]=3.
            out[:,2]=2.
            return out
        hook=d.head.register_forward_hook(force_token)
        h=torch.rand(2,64)
        _,pred=d.predict_block(h,torch.tensor([1,127]),torch.tensor([127,127]),8,1)
        self.assertEqual(pred.tolist(),[2,1])
        c=d.suppress_collisions(torch.tensor([[.5,.8,.4]]),torch.tensor([[1,1,1]]),
                                torch.ones(1,3,dtype=torch.bool))
        self.assertEqual(int(c.argmax()),1)
        self.assertTrue(c[0,0]<0 and c[0,2]<0)
        sizes=[]
        base=d.conditioned
        def observe(z,ids,*args):
            sizes.append(ids.shape[1])
            return base(z,ids,*args)
        d.conditioned=observe
        for steps in (1,2,4,8):
            sizes.clear()
            output=d.recall(torch.randn(2,24,64),steps=steps,length=32)
            self.assertEqual(sizes,[32]*(2*steps))
            self.assertEqual(len(output[0][-1]),32)
            self.assertNotIn('_',output[0][-1])
        hook.remove()

    def test_gates_and_orthogonality(self):
        from improvements.dlm_tree_v1.recall_eval import STATIC, navigate_batch
        self.assertEqual(STATIC['3'],(False,3,4,1,False))
        self.assertEqual(STATIC['4'],(False,3,4,8,False))
        g=dict(nll_drop=.1,salient_nll_drop=.25,pairwise_z_cos=.699,rouge_l=.25)
        self.assertTrue(phase_a_pass(g))
        self.assertFalse(phase_a_pass(dict(g,salient_nll_drop=.2499)))
        self.assertFalse(phase_a_pass(dict(g,pairwise_z_cos=.70)))
        self.assertFalse(phase_a_pass(dict(g,rouge_l=.2499)))
        b=dict(split_leaf_cos=.75,once_leaf_cos=.749,route_top2=.60,length_mae=10.)
        self.assertTrue(phase_b_pass(b))
        self.assertFalse(phase_b_pass(dict(b,length_mae=10.01)))
        self.assertFalse(phase_b_pass(dict(b,split_leaf_cos=.7499)))
        self.assertFalse(phase_b_pass(dict(b,once_leaf_cos=.75)))
        self.assertFalse(phase_b_pass(dict(b,route_top2=.5999)))
        z=torch.ones(8,24,64)
        self.assertAlmostEqual(pairwise(z).mean().item(),1.)
        roots=build([Root(Shape(i,i,i),torch.randn(1,24,64)) for i in range(24)],self.net)
        q=torch.randn(4,64)
        for query,row in zip(q,navigate_batch(roots,q,self.net,4)):
            self.assertEqual([n.meta for n,*_ in row],[n.meta for n,*_ in navigate(roots,query,self.net)])

    def test_transcript_filter(self):
        from improvements.dlm_tree_v1.dlm_backbone import PROMPT, MACRO, HEADER
        self.assertEqual(PROMPT,'\nDialogue transcript:\n'+HEADER)
        self.assertEqual(MACRO,'\nOne-sentence topic summary of the dialogue:\n'+HEADER)
        d = self.d
        self.assertEqual(set(d.banned_recall_ids.tolist()),{0,110,125,127})
        self.assertEqual(d.first_block_ids.tolist(),list(range(111,116)))
        def force(m,ins,out):
            out.zero_()
            out[:,[0,110,125,127]]=300.
            out[:,111]=200.
            out[:,116]=100.
        hook = d.head.register_forward_hook(force)
        h = torch.randn(1,64)
        token = torch.tensor([127])
        for begin,want in ((0,116),(16,111)):
            self.assertEqual(d.predict_block(h,token,token,1,0,begin)[1].item(),want)
        hook.remove()

    def test_centered_semantics(self):
        from improvements.dlm_tree_v1.train import fit_semantic,centered_semantic
        from improvements.dlm_tree_v1.recall_eval import embeddings
        texts = ['Hello','I live in SF','Welcome']
        raw = self.d.semantic(texts)
        self.d.set_enc(True)
        fit_semantic(self.d,self.net,texts)
        self.assertFalse(self.d.enc_enabled)
        torch.testing.assert_close(self.net.sem_mean,raw.mean(0,keepdim=True))
        ref = torch.nn.functional.normalize(raw-raw.mean(0),dim=-1)
        torch.testing.assert_close(centered_semantic(self.d,self.net,texts),ref)
        torch.testing.assert_close(embeddings(self.d,self.net,texts),ref)
        self.assertIn('sem_mean',self.net.state_dict())

    def test_spectral_recovery(self):
        from improvements.dlm_tree_v1.train import fit_subspace,levels,recover
        net = self.net
        z = torch.randn(16,24,64)
        fit_subspace(net,z,128)
        mu,V = net.merge.space.mu_z,net.merge.space.V
        torch.testing.assert_close(mu,z.mean(0,keepdim=True))
        torch.testing.assert_close(V.T@V,torch.eye(64),atol=2e-5,rtol=1e-5)
        self.assertIn('merge.space.V',net.state_dict())
        self.assertIn('merge.space.mu_z',net.state_dict())
        self.assertEqual(len(net.once.steps),1)
        self.assertEqual(len({id(s.out.weight) for s in net.split.steps}),4)
        self.assertTrue(all(s.out.weight.count_nonzero()==0 for s in net.split.steps))
        self.assertEqual(net.merge.fuse[-1].weight.count_nonzero(),0)
        layers,_,orders = levels(net,z,torch.randn(16,64))
        expected = ((z-mu)@V[:,:8])@V[:,:8].T+mu
        for head,n in ((net.once,1),(net.split,4)):
            recovered = recover(head,layers[-1],orders,n)[0]
            torch.testing.assert_close(recovered,expected,atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(net.macro_head(z),z)

    def test_noise_isolation(self):
        from improvements.dlm_tree_v1.train import levels,macro_loss,route_loss
        d,net = self.d,self.net
        freeze_phase(net,d,'B')
        z = torch.randn(8,24,64)
        layers,targets,orders = levels(net,z,torch.randn(8,64))
        loss = macro_loss(d,net,layers,orders,['test sentence']*8,torch.rand(128),{})
        loss += route_loss(net.route_head,layers[1],targets[1])
        loss.backward()
        self.assertTrue(all(p.grad is None for m in (net.merge,net.split,net.once)
                            for p in m.parameters()))
        self.assertGreater(net.macro_head.mlp[-1].weight.grad.norm().item(),0.)

    def test_full_canvas_ragged(self):
        d = self.d
        lengths = torch.tensor([12,16,17,23,31,32,33,63,95,96])
        z = torch.randn(len(lengths),24,64)
        def token(m,args,out):
            out.zero_()
            out[:,1] = 40.
        hook = d.head.register_forward_hook(token)
        observed = []
        def fake(states,ids,pad,select,prompt):
            self.assertEqual(ids.size(1),96)
            self.assertFalse((select & pad).any())
            self.assertTrue((ids[pad]==d.pad_id).all())
            if not observed:
                torch.testing.assert_close(pad,torch.arange(96)[None,:]>=lengths[:,None])
                self.assertTrue(ids[~pad].eq(d.mask).all())
                self.assertFalse(select[:,16:].any())
            observed.append(True)
            return torch.zeros(int(select.sum()),64)
        d.conditioned = fake
        for k in (1,2,4,8):
            traces = d.recall(z,steps=k,target_lengths=lengths)
            for trace,n in zip(traces,lengths.tolist()):
                for j,frame in enumerate(trace,1):
                    self.assertEqual(len(frame),n)
                    self.assertEqual(frame.count('B'),sum(min(16,n-i)*j//k for i in range(0,n,16)))
                self.assertEqual(trace[-1],'B'*n)
        hook.remove()

    def test_absolute_eot_boundary(self):
        d = self.d
        def force(m,args,out):
            out.zero_()
            out[:,126]=100.
            out[:,1]=50.
        hook = d.head.register_forward_hook(force)
        lengths = torch.tensor([12,17,23,55,96])
        z = torch.randn(len(lengths),24,64)
        traces = d.recall(z,steps=1,target_lengths=lengths)
        self.assertEqual([len(t[-1]) for t in traces],(.8*lengths).long().tolist())
        for k in (2,4,8):
            traces = d.recall(z,steps=k,target_lengths=lengths)
            for trace,n in zip(traces,lengths.tolist()):
                self.assertGreaterEqual(len(trace[-1]),int(n*.8))
                self.assertLessEqual(len(trace[-1]),n)
        hook.remove()

    def test_length_supervision(self):
        from improvements.dlm_tree_v1.train import length_loss
        head = self.net.length_head
        z,h = [torch.randn(3,24,64,requires_grad=True) for _ in range(2)]
        texts = ['a','b'*31,'c'*120]
        target = torch.tensor([2.,32.,96.])
        loss = length_loss(self.d,head,z,h,texts)
        torch.testing.assert_close(loss,sum(torch.nn.functional.smooth_l1_loss(head(x),target) for x in (z,h))/2)
        loss.backward()
        self.assertIsNone(z.grad)
        self.assertIsNone(h.grad)
        self.assertGreater(head.mlp[-1].weight.grad.norm().item(),0.)
        for bias,n in ((-100.,12.),(200.,96.)):
            with torch.no_grad():
                head.mlp[-1].bias.fill_(bias)
            self.assertTrue(head(z).eq(n).all())

    def test_macro_unbalanced(self):
        from improvements.dlm_tree_v1.models import macro_slots
        from improvements.dlm_tree_v1.tree_algo import join
        net = self.net
        leaves = [Root(Shape(i,i,i),torch.randn(1,24,64)) for i in range(3)]
        root = join(join(*leaves[:2],net.merge),leaves[2],net.merge)
        left,right = children(root,net)
        a,b = children(left,net)
        out = macro_slots(net.split,root.z,shapes=[root.meta])
        torch.testing.assert_close(out,(a.z+b.z+right.z)/3)
        self.assertFalse(out.requires_grad)
        torch.testing.assert_close(macro_slots(net.split,left.z,depth=1),(a.z+b.z)/2)

    def test_gate_control_and_time_prior(self):
        ids,pad=self.d.batch(['short','longer text'])
        _,g=self.net.leaf(self.d,ids,torch.rand_like(ids,dtype=torch.float),pad,True,False)
        torch.testing.assert_close(g,(~pad).float())
        routes = torch.tensor([[1.,0.],[.999,.001],[1.,0.]])[:,None,:]
        self.assertEqual(next(pairs(routes)),(0,1))

    def test_beam_four_final_two(self):
        from improvements.dlm_tree_v1.recall_eval import navigate_batch
        roots=build([Root(Shape(i,i,i),torch.randn(1,24,64)) for i in range(40)],self.net)
        calls=[]
        handle=self.net.split.register_forward_pre_hook(lambda m,a:calls.append(len(a[0])))
        q=torch.randn(1,64)
        hits=navigate_batch(roots,q,self.net,4)[0]
        self.assertEqual(calls,[4,4,4])
        self.assertEqual(len(hits),2)
        self.assertEqual([x[0].meta for x in hits],[x[0].meta for x in navigate(roots,q[0],self.net)])
        handle.remove()

    def test_shapes_and_depth(self):
        for k in (24,):
            net = modules(64, self.d.norm, self.d.emb, width=32,k=k)
            for d in (1,2,3):
                for chain in (True,False):
                    nodes = [Root(Shape(i,i,i),torch.randn(1,k,64)) for i in range(11)]
                    roots = build(nodes,net,depth=d,chain=chain)
                    self.assertEqual(len(roots), (11+2**d-1)//2**d)
                    self.assertTrue(all(tuple(r.z.shape)==(1,k,64) for r in roots))

    def test_stream(self):
        roots = []
        old = [p._version for p in self.net.parameters()]
        for i in range(9):
            writes = incremental_insert(roots, Root(Shape(i,i,i),torch.randn(1,24,64)),self.net)
            self.assertLessEqual(writes,3)
        self.assertEqual(len(roots),2)
        self.assertTrue(all(not n.z.requires_grad for n in roots))
        self.assertEqual(old, [p._version for p in self.net.parameters()])


if __name__ == '__main__':
    unittest.main()
