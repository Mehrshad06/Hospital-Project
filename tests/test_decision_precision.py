"""Boundary regressions: display rounding must never change a decision."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from sleeplab import inference


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value)

    def predict_proba(self, x):
        return np.tile([.8, .2], (len(x), 1))


class Stager:
    def predict_proba(self, x):
        p = np.zeros((len(x), 5))
        p[:1501, 0] = 1
        p[1501:, 2] = 1
        return p


class DecisionPrecisionTests(unittest.TestCase):
    def test_predict_uses_unrounded_measurements_for_decisions(self):
        n = 10000
        feat = pd.DataFrame({'epoch':range(n), 'time_h':np.arange(n)/120})
        sig = {'duration_s':n*30, 'montage':'B', 'present':[],
               'arrays':{'exg':(np.empty((0,0)),128,[]),
                         'slow':(np.full((3,n*30),97.),1,['SPO2','HR','POSITION'])}}
        bundle = {'stager':Stager(),'stager_features':[], 'apnea_features':[],
                  'apnea_clf':ConstantModel(0), 'apnea_count':ConstantModel(14.96/120), 'meta':{}}
        with patch.object(inference,'load_edf_signals',return_value=sig), \
                patch.object(inference,'edf_features',return_value=feat), \
                patch.object(inference,'yasa_probabilities',return_value=pd.DataFrame()), \
                patch.object(inference,'staging_table',return_value=feat), \
                patch.object(inference.NightPredictor,'_oximetry',return_value={'T90_pct_of_sleep':9.96}):
            s = inference.NightPredictor(bundle).predict(Path('synthetic.edf')).summary
        self.assertEqual(s['estimated_AHI'],15.)
        self.assertEqual(s['estimated_severity'],'mild')
        self.assertFalse(s['diagnoses']['moderate_to_severe_OSA (AHI >= 15/h)']['present'])
        self.assertEqual(s['sleep_efficiency_pct'],85.)
        self.assertTrue(s['diagnoses']['low_sleep_efficiency (< 85 %)']['present'])
        self.assertEqual(s['T90_pct_of_sleep'],10.)
        self.assertFalse(s['diagnoses']['sleep_related_hypoxemia (T90 >= 10 %)']['present'])

    def test_subindices_use_unrounded_ratio(self):
        n=80
        ep=pd.DataFrame({'stage':['R']*40+['N2']*40,
                         'expected_events':[9.96/120]*40+[5.02/120]*40})
        feat=pd.DataFrame({'pos_supine':[1.]*40+[0.]*40,
                           'pos_lateral':[0.]*40+[1.]*40,'pos_prone_upright':np.zeros(n)})
        out=inference.NightPredictor._sub_indices(ep,feat,pd.Series(True,index=ep.index),lambda x:x)
        self.assertEqual(out['AHI_REM'],10.)
        self.assertEqual(out['AHI_NREM'],5.)
        self.assertFalse(out['REM_related_OSA_suggested'])
        self.assertFalse(out['positional_OSA_suggested'])

    def test_exact_thresholds_remain_inclusive(self):
        s={'estimated_AHI':30.,'sleep_efficiency_pct':85.,'T90_pct_of_sleep':10.}
        d=inference.NightPredictor._diagnoses(s,6)
        self.assertTrue(d['severe_OSA (AHI >= 30/h)']['present'])
        self.assertTrue(d['sleep_related_hypoxemia (T90 >= 10 %)']['present'])
        self.assertFalse(d['low_sleep_efficiency (< 85 %)']['present'])


if __name__=='__main__':
    unittest.main()
