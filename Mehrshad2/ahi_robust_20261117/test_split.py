import unittest
from run import disjoint

class SplitTests(unittest.TestCase):
    def test_repeated_night_patient_rejected(self):
        with self.assertRaises(ValueError):disjoint(['A','A','B'],['C','A'])
    def test_disjoint_people_accepted(self):
        disjoint(['A','A','B'],['C','C'])

if __name__=='__main__':unittest.main()
