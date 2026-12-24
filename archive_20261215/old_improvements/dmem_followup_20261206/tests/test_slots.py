import unittest
from improvements.dmem_followup_20261206.slots import rewrite_root
from improvements.dmem_followup_20261206.common import parse

class SlotTests(unittest.TestCase):
    def test_only_stored_fields_replaced_and_source_not_needed_to_read(self):
        rows=[dict(ref=f'Narrator: The booking code for AldenA is A{i:04}Qb.',sentence_index=i,split='controlled_train',diagnostic_root=0,entities=['AldenA'],spans=[]) for i in range(64)]
        encoded,chosen,dropped,info=rewrite_root(rows);self.assertTrue(info['qualified']);self.assertTrue(all(parse(r['ref'])['value']=='ALPHA' for r in encoded));self.assertTrue(all(parse(r['ref'])['subject']=='alice' for r in encoded));self.assertEqual(len({r['source_reference'] for r in encoded}),64);self.assertEqual(len({r['ref'] for r in encoded}),1)
    def test_unstructured_root_remains_original(self):
        rows=[dict(ref='Speaker: Here is an unstructured utterance with 42 things.',sentence_index=i) for i in range(64)]
        encoded,chosen,dropped,info=rewrite_root(rows);self.assertFalse(info['qualified']);self.assertEqual([r['ref'] for r in encoded],[r['ref'] for r in rows])
if __name__=='__main__':unittest.main()
