# SPDX-License-Identifier: MIT
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from checkpoint import ShardedCheckpoint, npu_tensors, pack4, unpack4
from export import export, verify

LAYER = "model.language_model.layers.0."
NAMES = [LAYER + f"self_attn.{x}_proj" for x in "qkv"] + [LAYER + "mlp.down_proj"]
W8 = LAYER + "self_attn.o_proj"


def random_codes(rows, columns, seed):
    return torch.randint(-7, 8, (rows, columns), generator=torch.Generator().manual_seed(seed), dtype=torch.int8)


def write_model(directory, matrices):
    """A tiny checkpoint in the engine's format: {name: (4-bit codes, scales)}, plus one 8-bit matrix."""
    directory.mkdir()
    (directory / "bitwidth_manifest.json").write_text(json.dumps({"w4_targets": list(matrices)}))
    tensors = {}
    for name, (codes, scale) in matrices.items():
        rows, columns = codes.shape
        tensors[name + ".weight_packed"] = pack4(codes).view(torch.int32).view(rows, columns // 8).clone()
        tensors[name + ".weight_scale"] = scale.clone()
        tensors[name + ".weight_shape"] = torch.tensor([rows, columns])
    other = {W8 + ".weight_packed": random_codes(2, 8, 99), W8 + ".weight_scale": torch.ones(2),
             W8 + ".weight_shape": torch.tensor([2, 8])}
    weight_map = {}
    for filename, shard in (("model-00001.safetensors", tensors), ("model-00002.safetensors", other)):
        save_file(shard, directory / filename)
        weight_map.update({key: filename for key in shard})
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def synthetic_matrices(seed, rows=4, columns=64):
    return {name: (random_codes(rows, columns, seed + i), torch.rand(rows, 1) + .5) for i, name in enumerate(NAMES)}


def save_weights(path, matrices):
    """A weight set as calibrate.py writes it."""
    weights = {}
    for name, (q, s) in matrices.items():
        weights[name + ".q"], weights[name + ".s"] = q, s
    save_file(weights, path)


class Packing(unittest.TestCase):
    def test_low_nibble_first_offset_eight(self):
        codes = torch.tensor([[-7, 7, 0, 1]], dtype=torch.int8)
        self.assertEqual(pack4(codes).tolist(), [[0xf1, 0x98]])
        self.assertTrue(torch.equal(unpack4(pack4(codes)), codes))

    def test_round_trip_through_words(self):
        codes = random_codes(5, 32, 1)
        words = pack4(codes).view(torch.int32)
        self.assertTrue(torch.equal(unpack4(words), codes))

    def test_out_of_range_code(self):
        with self.assertRaises(AssertionError):
            pack4(torch.tensor([[-8, 0]], dtype=torch.int8))


class Checkpoint(unittest.TestCase):
    def test_read_and_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old, new = synthetic_matrices(10), synthetic_matrices(20)
            write_model(root / "base", old)
            codes, scale, bits = npu_tensors(root / "base")[1][NAMES[0]]
            self.assertEqual(bits, 4)
            self.assertTrue(torch.equal(codes, old[NAMES[0]][0]))
            self.assertTrue(torch.equal(scale, old[NAMES[0]][1]))
            self.assertTrue(torch.equal(ShardedCheckpoint(root / "base").matrix(NAMES[0])[0], codes))
            save_weights(root / "new.safetensors", new)
            changed = export(root / "base", root / "new.safetensors", root / "out")
            self.assertEqual(changed, ["model-00001.safetensors"])
            self.assertEqual(verify(root / "base", root / "new.safetensors", root / "out"), (4, 1))
            self.assertTrue((root / "out/model-00002.safetensors").samefile(root / "base/model-00002.safetensors"))

    def test_export_refuses_the_base_and_a_used_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_model(root / "base", synthetic_matrices(10))
            save_weights(root / "new.safetensors", synthetic_matrices(20))
            before = {p.name: p.read_bytes() for p in (root / "base").iterdir()}
            (root / "alias").symlink_to(root / "base")
            (root / "used").mkdir()
            (root / "used/kept").write_text("kept")
            for out in (root / "base", root / "alias", root / "used"):
                with self.assertRaises(ValueError):
                    export(root / "base", root / "new.safetensors", out)
            self.assertEqual({p.name: p.read_bytes() for p in (root / "base").iterdir()}, before)
            self.assertEqual([p.name for p in (root / "used").iterdir()], ["kept"])

    def test_export_from_a_snapshot_of_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_model(root / "blobs", synthetic_matrices(10))
            (root / "base").mkdir()
            for blob in (root / "blobs").iterdir():
                (root / "base" / blob.name).symlink_to(Path("../blobs") / blob.name)
            save_weights(root / "new.safetensors", synthetic_matrices(20))
            export(root / "base", root / "new.safetensors", root / "out")
            self.assertEqual(verify(root / "base", root / "new.safetensors", root / "out"), (4, 1))
            for path in (root / "out").iterdir():
                self.assertFalse(path.is_symlink(), path.name)
            self.assertTrue((root / "out/model-00002.safetensors").samefile(root / "blobs/model-00002.safetensors"))


if __name__ == "__main__":
    unittest.main()
