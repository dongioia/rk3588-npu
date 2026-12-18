# SPDX-License-Identifier: MIT
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from reconstruct import reconstruct


class TemporaryWeights(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "original"
        self.x = np.array([[-7, -2, -1.5, 0, 0.5, 1, 2, 7]], dtype="<f2")
        self.raw = b"head" + self.x.tobytes() + b"tail"
        self.source.write_bytes(self.raw)
        self.dest = tempfile.TemporaryFile(dir=temp.name)
        self.addCleanup(self.dest.close)

    def test_only_selected_weights_modified(self):
        view = np.memmap(self.source, mode="r", offset=4, shape=self.x.shape, dtype="<f2")
        with patch("reconstruct.GGUF") as model:
            model.return_value.matrix.return_value = view
            self.assertEqual(reconstruct(self.source, self.dest.fileno(), ["a"], False, 1), 16)
            self.assertRaises(ValueError, reconstruct, self.source, self.dest.fileno(), ["a"], True, 1)
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.dest.seek(0)
        self.assertEqual(self.dest.read(), b"head" + np.rint(self.x).tobytes() + b"tail")

    def test_reject_overlap(self):
        view = np.memmap(self.source, mode="r", offset=4, shape=self.x.shape, dtype="<f2")
        with patch("reconstruct.GGUF") as model:
            model.return_value.matrix.return_value = view
            self.assertRaises(ValueError, reconstruct, self.source, self.dest.fileno(), ["a","b"], False, 1)
