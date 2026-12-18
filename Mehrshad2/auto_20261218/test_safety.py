import unittest
import numpy as np
import pandas as pd
from run import separate,aggregate

class SafetyTests(unittest.TestCase):
    def test_patient_repeated_nights(self):
        with self.assertRaises(ValueError):separate(['a','a','b'],['a','c'])
    def test_automatic_aggregation(self):
        frame=pd.DataFrame({'rec_id':['a','a'],'stage':['W','N3'],'is_sleep':[False,True]})
        result=aggregate(frame,[1,2],[1,0])
        self.assertAlmostEqual(result.loc['a','raw'],120)
        changed=frame.assign(stage='W',is_sleep=False)
        pd.testing.assert_frame_equal(result,aggregate(changed,[1,2],[1,0]))
    def test_zero_sleep_fails(self):
        with self.assertRaises(ValueError):aggregate(pd.DataFrame({'rec_id':['a']}),[1],[0])
    def test_distinct_people(self):
        separate(['a','a'],['b'])

if __name__=='__main__':unittest.main()
