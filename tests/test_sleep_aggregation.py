import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

path=Path(__file__).resolve().parents[1]/'scripts/benchmark_sleep_probability.py'
spec=importlib.util.spec_from_file_location('sleep_benchmark',path)
benchmark=importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class SleepAggregationTests(unittest.TestCase):
    def test_binary_weights_equal_count_per_sleep_hour(self):
        f=pd.DataFrame({'rec_id':['a']*3+['b']*2})
        ahi,tst=benchmark.aggregate(f,[1,100,2,5,5],[1,0,1,0,0])
        self.assertAlmostEqual(ahi['a'],180.)
        self.assertEqual(tst['a'],1.)
        self.assertTrue(np.isnan(ahi['b']))

    def test_soft_weights_apply_to_numerator_and_denominator(self):
        f=pd.DataFrame({'rec_id':['a','a']})
        ahi,tst=benchmark.aggregate(f,[1,3],[.25,.75])
        self.assertEqual(ahi['a'],300.)
        self.assertEqual(tst['a'],.5)

    def test_invalid_inputs_rejected(self):
        f=pd.DataFrame({'rec_id':['a','a']})
        for w in [[1],[-.1,1],[np.nan,1],[0,1.1]]:
            with self.assertRaises(ValueError):
                benchmark.aggregate(f,[1,1],w)


if __name__=='__main__':
    unittest.main()
