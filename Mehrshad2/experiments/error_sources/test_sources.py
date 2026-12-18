import unittest
from run import breakdown

class TestBreakdown(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(breakdown(20,20,20,2,2),(0,0,0))

    def test_only_count(self):
        self.assertEqual(breakdown(30,30,20,2,2),(5,0,0))

    def test_only_gate(self):
        self.assertEqual(breakdown(20,30,20,2,2),(0,5,0))

    def test_only_time(self):
        self.assertEqual(breakdown(20,20,20,1,2),(0,0,10))

    def test_compensation(self):
        c,g,t=breakdown(30,40,20,4,2)
        self.assertAlmostEqual(c+g+t,0)
        self.assertNotEqual(c,0)

    def test_invalid(self):
        for value in [-1,float("nan"),float("inf")]:
            with self.assertRaises(ValueError):
                breakdown(value,1,1,1,1)
        with self.assertRaises(ValueError):
            breakdown(1,1,1,0,1)

if __name__=="__main__":
    unittest.main()
