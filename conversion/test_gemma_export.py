# SPDX-License-Identifier: MIT
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import gemma_export


def write_gguf(path, endian, *, missing_norm=False):
    def pack(fmt, *values):
        return struct.pack(endian + fmt, *values)

    def string(value):
        data = value.encode("utf-8")
        return pack("Q", len(data)) + data

    q = np.tile([7, -5.625, -5.625, -5.625, 5.625, 5.625, 5.625, 0], (16, 1))
    q[::2] *= -0.5
    q = q.astype(endian + "f2")
    embedding = np.arange(24, dtype=endian + "f2").reshape(3, 8)
    norm = np.linspace(0.5, 1.5, 8).astype(endian + "f4")
    arrays = {
        "token_embd.weight": embedding,
        "output_norm.weight": norm,
        "blk.0.attn_q.weight": q,
    }
    for kind, dims in {
        "attn_k": (8, 8), "attn_v": (8, 8), "attn_output": (8, 16),
        "ffn_gate": (16, 8), "ffn_up": (16, 8), "ffn_down": (8, 16),
    }.items():
        arrays[f"blk.0.{kind}.weight"] = np.ones(dims, dtype=endian + "f2")
    for kind in ("attn_norm", "attn_k_norm", "attn_q_norm", "post_attention_norm",
                 "ffn_norm", "post_ffw_norm"):
        arrays[f"blk.0.{kind}.weight"] = norm + np.float32(0.25)
    if missing_norm:
        del arrays["blk.0.attn_q_norm.weight"]

    desc, data = bytearray(), bytearray()
    for name, value in arrays.items():
        kind = int(value.dtype.itemsize == 2)
        desc += (string(name) + pack("I", value.ndim) + pack(f"{value.ndim}Q", *value.shape[::-1])
                 + pack("IQ", kind, len(data)))
        data += value.astype(endian + ("f2" if kind else "f4")).tobytes()
        data += b"\0" * (-len(data) % 32)
    header = (b"GGUF" + pack("IQQ", 3, len(arrays), 1)
              + string("general.architecture") + pack("I", 8) + string("gemma3") + desc)
    path.write_bytes(header + b"\0" * (-len(header) % 32) + data)
    return q, embedding, norm


def read_weights(path):
    data = path.read_bytes()
    size, = struct.unpack_from("<Q", data)
    header = json.loads(data[8:8 + size])
    header.pop("__metadata__")
    values = {}
    dtypes = {"F32": "<f4", "F16": "<f2", "I32": "<i4", "I64": "<i8"}
    end = 0
    for name, tensor in header.items():
        left, right = tensor["data_offsets"]
        if left != end:
            raise ValueError("noncontiguous Safetensors offsets")
        values[name] = np.frombuffer(data[8 + size + left:8 + size + right],
                                     dtype=dtypes[tensor["dtype"]]).reshape(tensor["shape"])
        end = right
    if end + 8 + size != len(data):
        raise ValueError("incorrect Safetensors size")
    return values


class GemmaExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.gguf"
        patcher = patch.dict(gemma_export.CONFIG, hidden_size=8, intermediate_size=16,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key, value in (("VOCAB_SIZES", (3,)), ("ROW_BLOCK", 3)):
            patcher = patch.object(gemma_export, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_tied_embedding_effective_norms_and_projection_order(self):
        q, embedding, norm = write_gguf(self.source, ">")
        default_error = None
        for fit in (False, True):
            with self.subTest(fit=fit):
                dest = self.root / str(fit)
                report = gemma_export.run(self.source, dest, fit=fit)
                self.assertEqual(report["source_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
                self.assertEqual(report["scale_method"], "fit" if fit else "absmax")
                for name, expected in report["files"].items():
                    self.assertEqual(expected, hashlib.sha256((dest / name).read_bytes()).hexdigest())

                cfg = json.loads((dest / "config.json").read_bytes())
                self.assertEqual(cfg["rk_norm_convention"], "effective")
                self.assertTrue(cfg["tie_word_embeddings"])
                self.assertEqual(cfg["vocab_size"], 3)
                group = cfg["quantization_config"]["config_groups"]["w4"]
                self.assertEqual(group["weights"]["num_bits"], 4)
                self.assertEqual(len(group["targets"]), 7)
                values = read_weights(dest / "model.safetensors")
                self.assertEqual(len(values), 29)
                self.assertNotIn("lm_head.weight", values)
                np.testing.assert_array_equal(values["model.embed_tokens.weight"], embedding)
                np.testing.assert_array_equal(values["model.norm.weight"], norm)
                np.testing.assert_array_equal(values["model.layers.0.self_attn.q_norm.weight"],
                                              norm + np.float32(0.25))

                stem = "model.layers.0.self_attn.q_proj.weight"
                np.testing.assert_array_equal(values[stem + "_shape"], [16, 8])
                words = values[stem + "_packed"].astype(np.uint32)
                codes = ((words >> np.arange(0, 32, 4, dtype=np.uint32)) & 15).astype(np.int32) - 8
                scales = values[stem + "_scale"]
                error = np.sum((codes * scales - q.astype(np.float32)) ** 2)
                if fit:
                    self.assertLess(error, default_error)
                else:
                    default_error = error
                    expected_scale = np.max(np.abs(q.astype(np.float32)), axis=1, keepdims=True) / 7
                    np.testing.assert_array_equal(scales, expected_scale)
                    np.testing.assert_array_equal(codes, np.rint(q.astype(np.float32) / expected_scale))

    def test_rejects_missing_norm_and_existing_destination(self):
        write_gguf(self.source, "<", missing_norm=True)
        dest = self.root / "checkpoint"
        with self.assertRaisesRegex(ValueError, "attn_q_norm"):
            gemma_export.run(self.source, dest)
        self.assertFalse(dest.exists())
        dest.mkdir()
        with self.assertRaises(FileExistsError):
            gemma_export.run(self.source, dest)


if __name__ == "__main__":
    unittest.main()
