import unittest
from ..semantics import assess,parse,quantity,atoms
from ..prepare import generate,audit,render
from ..frozen_previous.frozen_diag.legacy.data import controlled
class Tests(unittest.TestCase):
    def test_equivalence_and_role_reversal(self):
        r=controlled('train',1)[0];a,b=r['facts']['subject'],r['facts']['object'];v,p=r['facts']['value'],r['facts']['place']
        good=assess(r,f'{b} received {v} USD from {a} in {p}.')
        self.assertTrue(good['semantic_correct']);self.assertFalse(good['old_rule_accept'])
        bad=assess(r,f'{b} sent {v} dollars to {a} in {p}.');self.assertFalse(bad['semantic_correct']);self.assertTrue(bad['role_reversal_confirmed'])
        unit=assess(r,f'{a} sent {v} euros to {b} in {p}.');self.assertIn('unit',unit['mismatches'])
        self.assertIsNone(assess(r,'The payment seems to have been completed.')['semantic_correct'])
    def test_date_direction_and_word_number(self):
        self.assertEqual(quantity('one hundred'),quantity('100'));r=controlled('train',5)[4];a=r['facts']['subject']
        self.assertTrue(assess(r,f'{a} moved the meeting to July 18th from June 12th.')['semantic_correct'])
        self.assertFalse(assess(r,f'{a} moved the meeting from July 18 to June 12.')['semantic_correct'])
    def test_attached_units_date_format_and_case(self):
        r=controlled('train',1)[0];a,b=r['facts']['subject'],r['facts']['object'];v,p=r['facts']['value'],r['facts']['place']
        h=f'{a} has sent ${v} to {b} in {p}.'
        self.assertTrue(assess(r,h)['semantic_correct']);self.assertEqual(atoms(r,h)['numbers']['hit'],1);self.assertEqual(atoms(r,h)['units']['hit'],1)
        date=controlled('train',5)[4];a=date['facts']['subject']
        self.assertTrue(assess(date,f'Narrator:{a} has changed the appointment from 12 June to 18 July.')['semantic_correct'])
        code=controlled('train',3)[2];self.assertFalse(assess(code,code['ref'].replace(code['facts']['value'],code['facts']['value'].lower()))['semantic_correct'])
    def test_data_novelty_and_matching(self):
        train=controlled('train',512);rs=generate(train);result=audit(train,rs)
        self.assertEqual(len(rs),256);self.assertEqual(len(set(r['ref'] for r in rs)),256)
        for r in rs:self.assertTrue(assess(r,r['ref'])['semantic_correct'])
        for d in result['groups'].values():self.assertEqual(d['train_text_overlap'],0);self.assertEqual(d['train_fact_overlap'],0)
if __name__=='__main__':unittest.main()
