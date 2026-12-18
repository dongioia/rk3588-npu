# SPDX-License-Identifier: MIT
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gguf_source import GGUF


def fixture(order="<", alignment=64, *, offset=64, first_dims=(3, 2), second_type=0,
            extra=b"", second_dims=(2, 2)):
    def pack(fmt, *values):
        return struct.pack(order + fmt, *values)

    def string(value):
        return pack("Q", len(value)) + value

    def metadata(key, kind, value):
        return string(key) + pack("I", kind) + value

    def tensor(name, dims, kind, relative_offset):
        return (string(name) + pack("I", len(dims)) + pack(f"{len(dims)}Q", *dims)
                + pack("IQ", kind, relative_offset))

    table = [
        metadata(b"tokenizer.ggml.tokens", 9, pack("IQ", 8, 2) + string(b"") + string(b"b")),
        metadata(b"tokenizer.ggml.scores", 9, pack("IQff", 6, 2, 0.1, 0.2)),
        metadata(b"general.architecture", 8, string(b"gemma3")),
        metadata(b"output.weight", 7, b"\x00"),
    ]
    if alignment is not None:
        table.append(metadata(b"general.alignment", 4, pack("I", alignment)))
    if extra:
        table.append(extra)
    bins = [
        tensor(b"f16.weight", first_dims, 1, 0),
        tensor(b"f32.weight", second_dims, second_type, offset),
        tensor(b"norm.weight", (2,), 0, 128),
    ]
    header = b"GGUF" + pack("IQQ", 3, len(bins), len(table)) + b"".join(table + bins)
    alignment = alignment or 32
    return (header + b"\x00" * (-len(header) % alignment)
            + pack("6e", 1, -2, 3, 4, 5, 6).ljust(64, b"\x00")
            + pack("4f", 0.25, 3.5, 4.75, -1.125).ljust(64, b"\x00")
            + pack("2f", 1.0, 1.0))


class GGUFSource(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.gguf"

    def read(self, data):
        self.path.write_bytes(data)
        return GGUF(self.path)

    def test_map_matrices(self):
        for order, alignment in (("<", None), (">", 64)):
            with self.subTest(order=order, alignment=alignment):
                source = self.read(fixture(order, alignment))
                self.assertEqual(source.architecture, "gemma3")
                self.assertEqual(source.shapes, {"f16.weight": (2, 3), "f32.weight": (2, 2)})
                f16, f32 = source.matrix("f16.weight"), source.matrix("f32.weight")
                for matrix, dtype in ((f16, "f2"), (f32, "f4")):
                    self.assertIsInstance(matrix, np.memmap)
                    self.assertFalse(matrix.flags.writeable)
                    self.assertEqual(matrix.dtype, np.dtype(order + dtype))
                np.testing.assert_array_equal(f16, [[1, -2, 3], [4, 5, 6]])
                np.testing.assert_array_equal(f32, [[0.25, 3.5], [4.75, -1.125]])
                with self.assertRaises(KeyError):
                    source.matrix("norm.weight")

    def test_unsupported_matrix_is_indexed(self):
        source = self.read(fixture(second_type=8))
        self.assertEqual(source.shapes["f32.weight"], (2, 2))
        with self.assertRaisesRegex(ValueError, "F16 or F32"):
            source.matrix("f32.weight")

    def test_vector_view(self):
        source = self.read(fixture())
        self.assertNotIn("norm.weight", source.shapes)
        self.assertEqual(source.tensor_shapes["norm.weight"], (2,))
        norm = source.tensor("norm.weight")
        np.testing.assert_array_equal(norm, [1., 1.])
        self.assertFalse(norm.flags.writeable)

    def test_q8_rows(self):
        for order in ("<", ">"):
            raw = bytearray(fixture(order=order, second_type=8, second_dims=(32, 1)))
            struct.pack_into(order + "e32b", raw, len(raw) - 72, .5, *range(-16, 16))
            model = self.read(raw)
            np.testing.assert_array_equal(model.rows("f32.weight", [0])[0], np.arange(-16, 16) / 2)
            self.assertRaises(ValueError, model.rows, "f32.weight", [-1])
            self.assertRaises(ValueError, model.rows, "f32.weight", [1])
        truncated = self.read(fixture(second_type=8, second_dims=(32, 2)))
        self.assertRaises(ValueError, truncated.rows, "f32.weight", [0])

    def test_invalid_layouts(self):
        valid = fixture()
        tests = [
            (valid[:20], "truncated"),
            (valid[:-1], "data bounds"),
            (valid[:4] + struct.pack("<I", 2) + valid[8:], "version 3"),
            (fixture(alignment=3), "alignment"),
            (fixture(offset=65), "data offset"),
            (fixture(offset=128), "data offset"),
            (fixture(first_dims=(3, 16)), "data bounds"),
            (fixture(first_dims=(3, 0)), "zero tensor dimension"),
        ]
        for data, error in tests:
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    self.read(data)

    def test_metadata_length_and_kind(self):
        for fmt, args, error in (
            ("IQ", (8, 1 << 60), "truncated"),
            ("IIQ", (9, 8, 1 << 60), "truncated"),
            ("IIQ", (9, 12, 1 << 60), "truncated"),
            ("IIQ", (9, 9, 0), "unsupported"),
        ):
            with self.subTest(fmt=fmt, args=args):
                extra = struct.pack("<Q", 5) + b"extra" + struct.pack("<" + fmt, *args)
                with self.assertRaisesRegex(ValueError, error):
                    self.read(fixture(extra=extra))


if __name__ == "__main__":
    unittest.main()
