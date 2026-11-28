"""Crop-and-refine stage: off unless published, changes only the box around the lesion, keeps empty scans empty."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

import refine


class ConstantRefiner(torch.nn.Module):
    def __init__(self, logit):
        super().__init__(); self.logit = logit

    def forward(self, x):
        return torch.full_like(x, self.logit)


def refiners(logit=10.0):
    return refine.Refiners([ConstantRefiner(logit)], dict(box_margin=0.25, refiner_weight=0.5, crop_source_px=512))


class RefineStage(unittest.TestCase):
    def test_disabled_without_published_revision(self):
        with patch.object(refine, "REFINE_REVISION", None), patch.dict(os.environ, {}, clear=False):
            os.environ.pop(refine.LOCAL_DIR_ENV, None)
            self.assertFalse(refine.refinement_enabled())

    def test_switch_off_env(self):
        with patch.object(refine, "REFINE_REVISION", "abc"), patch.dict(os.environ, {refine.ENABLE_ENV: "0"}):
            self.assertFalse(refine.refinement_enabled())

    def test_only_the_padded_box_changes(self):
        p1 = np.zeros((256, 256), np.float32); p1[100:140, 80:160] = 0.9
        out = refine.refine_probability(np.full((400, 500), 128, np.uint8), p1, refiners(10.0))
        # box = rows 90..150, cols 60..180 (25% padding); inside -> 0.5*1 + 0.5*p1, outside untouched
        np.testing.assert_allclose(out[95, 70], 0.5 * 1.0 + 0.5 * 0.0, atol=1e-4)
        np.testing.assert_allclose(out[120, 120], 0.5 * 1.0 + 0.5 * 0.9, atol=1e-4)
        self.assertEqual(out[10, 10], 0.0)
        self.assertEqual(out[200, 220], 0.0)

    def test_empty_prediction_is_left_alone(self):
        p1 = np.full((256, 256), 0.1, np.float32)
        out = refine.refine_probability(np.zeros((300, 300), np.uint8), p1, refiners(10.0))
        np.testing.assert_array_equal(out, p1)


if __name__ == "__main__":
    unittest.main()
