import unittest
from run import bins, components


class TestOnsets(unittest.TestCase):
    def test_boundary_and_multiple_starts(self):
        self.assertEqual(bins([-1, 0, 9.9, 10, 30], 10, 3).tolist(), [2, 1, 0])

    def test_time_only(self):
        count, time = components(20, 2, 20, 4)
        self.assertEqual(count, 0)
        self.assertEqual(time, 5)

    def test_compensating_errors(self):
        count, time = components(30, 3, 20, 2)
        self.assertAlmostEqual(count, -time)
        self.assertGreater(count, 0)

    def test_zero_sleep(self):
        with self.assertRaises(ValueError):
            components(1, 0, 1, 2)
