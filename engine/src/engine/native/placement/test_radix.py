# SPDX-License-Identifier: AGPL-3.0-only
"""Integer feasibility of a proposed Inkling schedule. No Rocket submission."""
import unittest


def digits(z, base):
    # C++ signed division truncates toward zero.
    high = abs(z) // base
    if z < 0:
        high = -high
    return z - base * high, high


class Radix(unittest.TestCase):
    def test_signed_codes(self):
        for v in range(-62, 63, 2):
            for odd in range(1, 32, 2):
                z = (v // 2) * odd
                low, high = digits(z, 8)
                self.assertLessEqual(abs(low), 7)
                self.assertLessEqual(abs(high), 120)
                self.assertLessEqual(abs(high * 256 * -128), 2**31 - 1)
                for x in range(-128, 128):
                    acc = high * x
                    for _ in range(3):
                        acc += acc
                    self.assertEqual(acc + low * x, z * x)
        # A smaller power of two fails for a valid extreme.
        self.assertGreater(digits(31 * 31, 4)[1], 127)

    def test_block(self):
        self.assertLess(256 * 128 * (120 * 8 + 7), 2**31)
        self.assertLess(128 * 128 * 31 * 31, 2**24)
        for xs in ([-128]*256, [127]*256, [-128, 127]*128, [1, -1]*128):
            for zs in ([961]*256, [-961]*256, [961, -961]*128,
                       [-960, 959, -7, 0]*64):
                ref = sum(x*z for x, z in zip(xs, zs))
                for base in (8, 16):
                    lo, hi = zip(*(digits(z, base) for z in zs))
                    acc = sum(x*h for x, h in zip(xs, hi))
                    for _ in range(base.bit_length()-1):
                        acc += acc
                    self.assertEqual(acc + sum(x*l for x, l in zip(xs, lo)), ref)

    def test_schedule(self):
        blocks = 9
        products, adds = 2, 4
        per_chain = 18 // (products + adds)
        self.assertEqual(divmod(blocks, per_chain), (3, 0))
        self.assertEqual((per_chain * products, per_chain * adds), (6, 12))
        self.assertEqual(per_chain * (products + adds), 18)
        self.assertEqual((per_chain * products) % 2, 0)


if __name__ == '__main__':
    unittest.main()
