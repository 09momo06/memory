import unittest
from improvements.a2_diagnostics_20261130.spans import typed_spans,token_offsets
class Spans(unittest.TestCase):
    def test_curly_negation_and_unknown_alignment(self):
        text='John: I don’t owe Mary 4 dollars.'
        spans=typed_spans(dict(ref=text))
        self.assertTrue(any(s['category']=='negation' and s['text']=='don’t' for s in spans))
        pieces=['▁John',':','▁I','▁don','<unk>','t','▁owe','▁Mary','▁4','▁dollars','.']
        offsets,diffs=token_offsets(pieces,text)
        self.assertEqual([text[p] for p in offsets[4]],['’'])
        self.assertEqual(''.join(text[p] for p in offsets[7]).strip(),'Mary')
    def test_six_categories(self):
        r=dict(ref='Narrator: John did not pay Mary 4 dollars; he moved the date from June 12 to July 18.',entities=['John','Mary'])
        self.assertEqual({x['category'] for x in typed_spans(r)},{'name','number','unit','negation','date','modification'})

    def test_cannot_and_time_units(self):
        s=typed_spans(dict(ref='John: I cannot pay for six years or 3 hours.'))
        self.assertTrue(any(x['category']=='negation' and x['text']=='cannot' for x in s))
        self.assertTrue(any(x['category']=='unit' and x['text']=='years' for x in s))
