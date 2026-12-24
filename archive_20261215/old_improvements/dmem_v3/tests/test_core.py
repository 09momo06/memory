import unittest,tempfile,json
from pathlib import Path
import numpy as np
import torch
from improvements.dmem_v3.codecs import *
from improvements.dmem_v3.metrics import *
from improvements.dmem_v3.transforms import Transform
from improvements.dmem_v3.models import build
from improvements.dmem_v3.losses import vector_loss
from improvements.dmem_v3.data import groups,controlled

class Core(unittest.TestCase):
    def test_number_spans(self):
        self.assertEqual(counts(numbers('A: 4.'),numbers('A: 14.'))['hit'],0)
        self.assertEqual(numbers('A: 4.',True),numbers('A: four.',True))
        self.assertNotEqual(numbers('A: -4 kg'),numbers('A: 4 kg'))
        self.assertNotEqual(numbers('A: 3.5 kg'),numbers('A: 3.5 km'))
        self.assertEqual(numbers('A: AB123Q'),['AB123Q'])
        self.assertEqual(counts(['4','4'],['4'])['hit'],1)
        self.assertEqual(counts(names('A: I met John.'),names('A: I met Johnson.'))['hit'],0)
        self.assertEqual(rate(counts([],[]))['f1'],None)
        self.assertEqual(numbers('A: 10:30'),['10:30'])
        self.assertEqual(numbers('A: 2026-01-12'),['2026-01-12'])
    def test_controlled_relations(self):
        for split in ('train','valid','test'):
            for r in controlled(split,12):
                self.assertTrue(relation_ok(r,r['ref']),r)
                if r['facts']['relation']=='payment':
                    a,b=r['facts']['subject'],r['facts']['object'];h=r['ref'].replace(a,'TEMP').replace(b,a).replace('TEMP',b)
                    self.assertFalse(relation_ok(r,h))
                    self.assertFalse(relation_ok(r,r['ref'].replace('dollars','kg')))
    def test_coordinates(self):
        d=8;q,_=np.linalg.qr(np.random.default_rng(3).normal(size=(d,d)))
        t=Transform(np.arange(d),np.ones(d)*2,np.arange(d)+1,q,np.arange(d)+1)
        m=torch.randn(3,d)
        torch.testing.assert_close(t.from_u(t.to_u(m)),m,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(t.from_z(t.to_z(m)),m,atol=1e-5,rtol=1e-5)
        u=t.to_u(m);v=u+torch.randn_like(u)
        torch.testing.assert_close(((t.from_u(v)-m)**2).sum(),((v-u)**2*t.scale**2).sum(),atol=1e-3,rtol=1e-4)
    def test_groups(self):
        a=np.array([[0,0],[0,1],[0,2],[0,3],[1,0],[1,1],[2,2],[2,3]])
        self.assertEqual(groups(a).tolist(),[[0,1,2,3]])
    def test_serialization(self):
        x=np.random.default_rng(1).normal(size=(2,4,16,1024)).astype(np.float32)
        for widths in (CHAIN,BALANCED):
            blob=pack(x,widths);self.assertEqual(len(blob),2*32768)
            y=unpack(blob,2,widths);o=mask(widths).numpy()
            self.assertTrue(np.array_equal(y,np.where(o,x.reshape(2,64,1024).astype(np.float16).astype(np.float32),0)))
            with self.assertRaises(ValueError):unpack(blob[:-1],2,widths)
    def test_masks_rollout_gradients(self):
        c=dict(width=16,layers=1,steps=3,context=True);model=build('A3-T',c)
        torch.nn.init.normal_(model.out.weight,std=.02)
        root=torch.randn(2,64,1024);o=mask();root=root*o
        y,states=model(root,o,True)
        for s in states:torch.testing.assert_close(s[o.expand_as(s)],root[o.expand_as(s)])
        self.assertGreater(float((states[1]-states[0]).abs().sum()),0)
        states[0].retain_grad();y.sum().backward()
        self.assertGreater(float(states[0].grad.abs().sum()),0)
    def test_missing_denominator(self):
        t=Transform(np.zeros(8),np.ones(8),np.zeros(8),np.eye(8),np.ones(8))
        p=torch.ones(2,3,8);g=torch.zeros_like(p);o=torch.zeros(1,3,8,dtype=torch.bool)
        _,loss=vector_loss(p,g,o,t)
        self.assertAlmostEqual(float(loss['missing']),.5)
        _,loss=vector_loss(p,g,~o,t)
        self.assertEqual(float(loss['missing']),0)
    def test_learned_encoders(self):
        c=dict(width=16,layers=1,steps=1,context=True);x=torch.randn(1,64,1024)
        for name in ('B1-T','B2-T'):
            m=build(name,c);y=m(x,mask());y.square().mean().backward()
            encoder=m.encoder if name=='B1-T' else m.inp
            self.assertTrue(torch.isfinite(encoder.weight.grad).all())
            self.assertGreater(float(encoder.weight.grad.abs().sum()),0)
