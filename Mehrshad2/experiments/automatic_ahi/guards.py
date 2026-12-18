"""Dependency-free checks shared by future automatic AHI experiments."""

import math


def patient_partition(train, test):
    train, test = list(train), list(test)
    if not train or not test:
        raise ValueError("Empty patient partition")
    if any(
        v is None or str(v).strip() == "" or str(v).lower() == "nan"
        for v in train + test
    ):
        raise ValueError("Missing patient ID")
    if set(train).intersection(test):
        raise ValueError("Patient overlap")


def epoch_inputs(keys, counts, sleep):
    keys, counts, sleep = list(keys), list(counts), list(sleep)
    if not keys or len(keys) != len(counts) or len(keys) != len(sleep):
        raise ValueError("Empty or misaligned epoch inputs")
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate recording/epoch keys")
    if any(not math.isfinite(float(x)) or x < 0 for x in counts):
        raise ValueError("Event counts must be finite and nonnegative")
    if any(not math.isfinite(float(x)) or not 0 <= x <= 1 for x in sleep):
        raise ValueError("Invalid sleep probability")


def complete_grid(epochs, expected):
    if list(epochs) != list(range(expected)):
        raise ValueError("Missing, duplicate or reordered epochs")
