import unittest
import numpy as np
from .run import scores,eligible
class GateTests(unittest.TestCase):
 def test_self_exclusion_and_cross_leaf_duplicate(self):
  x=np.eye(64,1024);x[16]=x[0];a,b,i,j=scores(x)[0]
  self.assertEqual(a,0);self.assertEqual(b,1);self.assertNotEqual(i,0);self.assertEqual(j,16);self.assertFalse(eligible(a,b))
 def test_distinct_leaf_clusters(self):
  x=np.zeros((64,1024))
  for slot in range(64):x[slot,slot//16]=1
  for a,b,i,j in scores(x):self.assertTrue(eligible(a,b));self.assertEqual(a,1);self.assertEqual(b,0)
 def test_inclusive_boundary(self):
  self.assertTrue(eligible(.05,0));self.assertFalse(eligible(.049999,0))
 def test_bad_vectors(self):
  with self.assertRaises(ValueError):scores(np.zeros((64,1024)))
  x=np.eye(64,1024);x[0,0]=np.nan
  with self.assertRaises(ValueError):scores(x)
if __name__=='__main__':unittest.main()
