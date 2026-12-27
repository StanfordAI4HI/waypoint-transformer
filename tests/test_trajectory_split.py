"""Run from the repo root with PYTHONPATH=src python -m unittest discover -s tests."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from wt.dataset import D4RLRvSGDataModule, D4RLRvSRDataModule


class TrajectorySplitTest(unittest.TestCase):
    def setUp(self):
        # Four two-step episodes, each identified by its first observation.
        self.env = SimpleNamespace(
            spec=SimpleNamespace(id="hopper-medium-v2"),
            get_dataset=lambda: dict(
                observations=np.repeat(np.arange(4), 2).reshape(-1, 1),
                actions=np.zeros((8, 1)),
                rewards=np.repeat([1000., 2000., 3000., 4000.], 2),
                terminals=np.tile([False, True], 4),
                timeouts=np.zeros(8, dtype=bool),
            ),
        )

    def test_split(self):
        for cls in (D4RLRvSRDataModule, D4RLRvSGDataModule):
            with self.subTest(module=cls.__name__):
                module = cls(self.env, batch_size=2, val_frac=0.25, seed=1)
                with patch("numpy.random.permutation", return_value=np.array([2, 0, 1, 3])):
                    module.setup("fit")
                train = module.data_train.trajectories
                val = module.data_val.trajectories
                self.assertEqual([t["observations"][0, 0] for t in train], [2, 0, 1])
                self.assertEqual([t["observations"][0, 0] for t in val], [3])
                if cls is D4RLRvSRDataModule:
                    self.assertEqual(module.data_val.normalization_const, 6000.)

    def test_validation_disabled(self):
        for cls in (D4RLRvSRDataModule, D4RLRvSGDataModule):
            with self.subTest(module=cls.__name__):
                module = cls(self.env, batch_size=2, val_frac=0, seed=1)
                module.setup()
                self.assertEqual(len(module.data_train.trajectories), 4)
                self.assertIsNone(module.data_val)

    def test_positive_fraction_needs_a_held_out_episode(self):
        for cls in (D4RLRvSRDataModule, D4RLRvSGDataModule):
            with self.subTest(module=cls.__name__):
                module = cls(self.env, batch_size=2, val_frac=0.1, seed=1)
                with self.assertRaisesRegex(ValueError, "val_frac"):
                    module.setup()
