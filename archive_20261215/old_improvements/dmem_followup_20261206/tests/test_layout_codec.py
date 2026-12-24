import unittest
import numpy as np
from improvements.dmem_followup_20261206 import layout_codec as codec

class LayoutTests(unittest.TestCase):
    def test_actual_bytes_nonprefix_indices_and_quantized_roundtrip(self):
        u=np.random.default_rng(17).normal(size=(2,4,16,1024)).astype('float32');idx=[list(range(w-32))+list(range(992,1024)) for w in [128,128,256,512]];config=codec.dump(idx);self.assertEqual(len(config),2064);self.assertEqual(codec.load(config),idx)
        b=codec.pack(u,idx);self.assertEqual(len(b),2*32768);r=codec.unpack(b,2,idx);m=np.broadcast_to(codec.mask(idx).numpy(),r.shape);q=u.astype('<f2').astype('float32').reshape(2,64,1024);np.testing.assert_array_equal(r[m],q[m]);self.assertEqual(np.count_nonzero(r[~m]),0)
    def test_balanced_payload_same32KiB(self):
        idx=[list(range(256)) for _ in range(4)];self.assertEqual(len(codec.pack(np.zeros((1,4,16,1024),dtype='float32'),idx)),32768);self.assertEqual(int(codec.mask(idx).sum()),16384)
if __name__=='__main__':unittest.main()
