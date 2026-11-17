import sys
from pathlib import Path
import itertools
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_study import decode,transition_matrix,smooth_nights


class DecoderTests(unittest.TestCase):
    def test_matches_exhaustive_search(self):
        rng=np.random.default_rng(11)
        p=rng.dirichlet(np.ones(5),size=4)
        t=rng.dirichlet(np.ones(5),size=5)
        def score(path):
            return sum(np.log(p[i,s]) for i,s in enumerate(path))+.2*sum(np.log(t[a,b]) for a,b in zip(path[:-1],path[1:]))
        expected=max(itertools.product(range(5),repeat=4),key=score)
        np.testing.assert_array_equal(decode(p,t),expected)

    def test_zero_strength_is_independent_argmax(self):
        rng=np.random.default_rng(2);p=rng.dirichlet(np.ones(5),size=20)
        np.testing.assert_array_equal(decode(p,np.full((5,5),.2),0),p.argmax(1))

    def test_training_transitions_exclude_gaps_and_night_boundaries(self):
        d=pd.DataFrame({'rec_id':['a','a','a','b'],'epoch':[0,1,3,0],'stage':['W','N1','N2','R']})
        t=transition_matrix(d)
        expected=np.ones((5,5));expected[0,1]+=1;expected/=expected.sum(1,keepdims=True)
        np.testing.assert_allclose(t,expected)

    def test_decode_resets_after_gap_and_between_nights(self):
        f=pd.DataFrame({'rec_id':['a','a','b'],'epoch':[0,2,0]})
        p=np.full((3,5),.01);p[0,0]=.96;p[1,1]=.96;p[2,2]=.96
        t=np.eye(5)*.999+np.ones((5,5))*.0002
        np.testing.assert_array_equal(smooth_nights(f,p,t),[0,1,2])


if __name__=='__main__':unittest.main()
