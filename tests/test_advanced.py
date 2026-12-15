import unittest
import pandas as pd
from src.advanced import metrics_at, financial
class Tests(unittest.TestCase):
    def test_threshold(self):
        m=metrics_at([0,0,1,1],[.1,.8,.4,.9],.5)
        self.assertEqual([m[k] for k in ['TN','FP','FN','TP']],[1,1,1,1])
    def test_cost(self):
        f=financial(pd.DataFrame({'Class':[0,1,1],'Amount':[5,100,50],'score':[.9,.9,.1]}),.5,10,.8)
        self.assertEqual(f['benefit'],60)
if __name__=='__main__': unittest.main()
