import unittest
from ..field_errors import code_details,unit_details
from ..common import pack,unpack,mask
import numpy as np
class ProtocolTests(unittest.TestCase):
    def test_code_case_leading_zero_and_extras(self):
        r=dict(facts=dict(value='A0123Qa'))
        self.assertTrue(code_details(r,'Code A0123Qa.')['exact']);self.assertFalse(code_details(r,'Code A0123QA.')['exact']);self.assertFalse(code_details(r,'Code A123Qa.')['exact'])
        self.assertEqual(code_details(r,'A0123Qa and A9999QZ.')['extra_candidates'],['A9999QZ'])
    def test_unit_alias_and_real_change(self):
        r=dict(facts=dict(relation='payment'))
        self.assertEqual(unit_details(r,'95$')['error_type'],'correct');self.assertEqual(unit_details(r,'95 euros')['error_type'],'wrong_unit')
    def test_real_bytes_and_leaf_prefix_order(self):
        x=np.arange(64*1024,dtype=np.float32).reshape(1,4,16,1024)%37;b=pack(x);self.assertEqual(len(b),32768);y=unpack(b,1)
        for leaf,w in enumerate([128,128,256,512]):
            np.testing.assert_array_equal(y[:,leaf*16:(leaf+1)*16,:w],x[:,leaf,:,:w]);self.assertTrue(np.all(y[:,leaf*16:(leaf+1)*16,w:]==0))
if __name__=='__main__':unittest.main()
