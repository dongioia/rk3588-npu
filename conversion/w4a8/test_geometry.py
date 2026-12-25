# SPDX-License-Identifier: MIT
import unittest

import torch

from calibrate import quantize
from emulator import DEVICE
from geometry import first_tile_excess, fused_groups, overflowing_rows, safe_tile_mask


def largest_safe_tile(codes):
    return safe_tile_mask(codes.cpu().to(torch.int8)).bit_length() * 32


class Bounds(unittest.TestCase):
    def test_limit_of_the_accumulator(self):
        # 8 per positive code of 1 on the lower side: 4096 columns give 32768, the upper side 28672
        codes = torch.zeros(1, 4096, dtype=torch.int8)
        codes[0, :4095] = 1
        self.assertFalse(bool(overflowing_rows(codes.float(), 4096).any()))
        codes[0, :] = 3
        self.assertTrue(bool(overflowing_rows(codes.float(), 2048).any()))
        self.assertGreater(float(first_tile_excess(codes.float(), 2048)), 0)

    def test_two_implementations_agree(self):
        generator = torch.Generator().manual_seed(5)
        codes = torch.randint(-7, 8, (64, 4096), generator=generator, dtype=torch.int8)
        mask = safe_tile_mask(codes)
        for t in range(1, 65):
            self.assertEqual(bool(mask >> (t - 1) & 1), not bool(overflowing_rows(codes.float(), 32 * t).any()), t)

    def test_fused_groups(self):
        layer = "model.language_model.layers.3."
        names = {layer + "self_attn.q_proj", layer + "self_attn.v_proj", layer + "mlp.down_proj"}
        self.assertEqual(list(fused_groups(names)), [[layer + "self_attn.q_proj", layer + "self_attn.v_proj"],
                                                     [layer + "mlp.down_proj"]])


class TileLimit(unittest.TestCase):
    """quantize() on random data must end with the largest safe K tile exactly at the requested one."""

    def check(self, weight, inputs, k_tile):
        (codes, scale), rescaled, tight = quantize(weight, inputs.T @ inputs, k_tile)
        self.assertEqual(codes.dtype, torch.int8)
        self.assertEqual(tuple(scale.shape), (len(weight), 1))
        self.assertLessEqual(int(codes.abs().max()), 7)
        self.assertFalse(bool(overflowing_rows(codes.float(), k_tile).any()))
        self.assertTrue(tight)
        self.assertEqual(largest_safe_tile(codes), k_tile)
        return rescaled

    def test_uniform_rows(self):
        torch.manual_seed(1)
        for k, rows, k_tile in ((2560, 64, 1728), (2560, 64, 1376)):
            inputs = torch.randn(3000, k, device=DEVICE) * torch.rand(k, device=DEVICE)
            weight = torch.randn(rows, k) * (.5 + torch.rand(rows, 1))
            self.check(weight, inputs, k_tile)

    def test_heavier_second_tile(self):
        # no uniform scale can fill the first tile: exercises the last resort on one row
        torch.manual_seed(1)
        k, rows, k_tile = 2560, 32, 1824
        gain = torch.ones(k, device=DEVICE)
        gain[:k_tile + 32] = .8
        inputs = torch.randn(3000, k, device=DEVICE) * gain
        self.check(torch.randn(rows, k) * gain.cpu(), inputs, k_tile)


if __name__ == "__main__":
    unittest.main()
