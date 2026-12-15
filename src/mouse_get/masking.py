"""Whole-region masks following GET dataset/augmentation.py at 72f0b57."""
import numpy as np


def fixed_count_mask(length, ratio, rng):
    count = int(length * ratio)
    if not 0 < count < length:
        raise ValueError("A pretraining window requires both visible and hidden regions")
    mask = np.zeros(length, dtype=np.int64)
    mask[length - count:] = 1
    rng.shuffle(mask)
    return mask


def mask_transform(features, unused_mask, labels, *, ratio):
    """Use the upstream Zarr transform hook after disabling its Bernoulli sampler."""
    return features, fixed_count_mask(len(features), ratio, np.random), labels
