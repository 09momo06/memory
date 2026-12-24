import unittest,os,re
import torch
from improvements.dmem_v3.sonar_bridge import Bridge
@unittest.skipUnless(os.environ.get('DMEM_V3_TOKENIZER_TEST')=='1','requires cached SONAR tokenizer; enable DMEM_V3_TOKENIZER_TEST=1')
class TokenWeights(unittest.TestCase):
    def test_explicit_gold_preserves_unit_negation_weighting(self):
        import fairseq2
        from fairseq2.data.text.tokenizers import get_text_tokenizer_hub
        fairseq2.setup_fairseq2();b=Bridge.__new__(Bridge);b.device=torch.device('cpu')
        b.tokenizer=get_text_tokenizer_hub().load('text_sonar_basic_encoder')
        b.encoder=b.tokenizer.create_encoder(task='translation',lang='eng_Latn',mode='target',device=b.device)
        b.cache={};b.truncated=0;b.alignment_diffs=0
        text='Narrator: Alden paid Brina 4 dollars and did not carry 8 kg.'
        gold=[m.span() for m in re.finditer(r'Alden|Brina|4|8',text)]
        seq,old=b.tokenize(text,gold,span_policy='explicit_gold_only')
        _,new=b.tokenize(text,gold,span_policy='full_critical_spans')
        for word in ('not','dollars','kg'):
            spans=[m.span() for m in re.finditer(r'\b'+word+r'\b',text)]
            _,required=b.tokenize(text,spans,span_policy='explicit_gold_only')
            selected=required==5
            self.assertGreater(int(selected.sum()),0)
            self.assertTrue(torch.all(new[selected]==5),word)
            self.assertTrue(torch.all(old[selected]==1),word)
        self.assertEqual(int(new[:2].sum()),0);self.assertEqual(float(new[-1]),1)
