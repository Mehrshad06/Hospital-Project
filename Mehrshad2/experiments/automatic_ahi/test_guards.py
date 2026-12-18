import unittest
from guards import patient_partition, epoch_inputs, complete_grid


class GuardTests(unittest.TestCase):
    def test_repeated_patient(self):
        with self.assertRaises(ValueError):
            patient_partition(["a", "a"], ["b", "a"])

    def test_missing_patient(self):
        for v in [None, "", "nan"]:
            with self.assertRaises(ValueError):
                patient_partition(["a"], [v])

    def test_valid_patient_partition(self):
        patient_partition(["a", "a"], ["b"])

    def test_invalid_counts(self):
        for v in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                epoch_inputs([("a", 0)], [v], [1])

    def test_alignment(self):
        with self.assertRaises(ValueError):
            epoch_inputs([("a", 0)], [1, 2], [1])

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            epoch_inputs([("a", 0), ("a", 0)], [1, 2], [1, 1])

    def test_probability(self):
        with self.assertRaises(ValueError):
            epoch_inputs([("a", 0)], [1], [1.1])

    def test_grid_gap(self):
        with self.assertRaises(ValueError):
            complete_grid([0, 2], 3)

    def test_valid_inputs(self):
        epoch_inputs([("a", 0)], [1], [0.5])
        complete_grid([0, 1], 2)


if __name__ == "__main__":
    unittest.main()
