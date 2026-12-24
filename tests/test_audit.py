import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
import unittest
from audit import check,load,summarize,pairs,ROOT
class AuditTests(unittest.TestCase):
    def setUp(self):
        self.x=load(ROOT/'data/per_utterance.csv');self.a=load(ROOT/'data/directions.csv')
    def test_stats(self):
        s=check(self.x[::-1],self.a);g=summarize(s);self.assertEqual(len(g),48)
        self.assertAlmostEqual(g[5]['mean'],6.14138180268)
        self.assertEqual(g[4]['negative'],23);self.assertEqual(pairs(s)[0]['positive_gap'],30)
        self.assertAlmostEqual(pairs(s)[0]['paired_gap'],3.069724,places=5)
    def test_duplicate(self):
        with self.assertRaises(ValueError): check(self.x+[self.x[0]],self.a)
    def test_missing(self):
        with self.assertRaises(ValueError): check(self.x[1:],self.a)
    def test_bad_input(self):
        for k,v in [('valid','False'),('sisdr_db','nan'),('sisdr_improvement_db','3'),('active_samples','4')]:
            with self.subTest(k=k), self.assertRaises(ValueError):check([dict(self.x[0],**{k:v})]+self.x[1:],self.a)
    def test_wrong_split(self):
        self.a[0]['split']='val'
        with self.assertRaises(ValueError):check(self.x,self.a)
    def test_unpaired(self):
        self.a[0]['rt60_target_s']='0.6'
        with self.assertRaises(ValueError):check(self.x,self.a)
if __name__=='__main__': unittest.main()
