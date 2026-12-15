import math
import unittest

import check_window_ppl as check


class WindowPpl(unittest.TestCase):
    def setUp(self):
        self.data = dict(inputs_i32le_sha256=check.INPUTS, targets_i32le_sha256=check.TARGETS,
                         target_positions_zero_based_inclusive=[257, 511],
                         nll_sum_by_window={k: [255 * math.log(2)] * 32
                                            for k in ("rocket", "cpu-q4", "cpu-q8", "bsp-open")})
        self.rows = self.data["nll_sum_by_window"]["rocket"]

    def test_pool_before_exponentiating(self):
        self.rows[:16] = [0] * 16
        result = check.summarize(self.data)
        self.assertAlmostEqual(result["ppl"]["rocket"], math.sqrt(2))
        comparison = result["rocket_vs_reference"]["cpu-q4"]
        self.assertEqual(comparison["windows_lower_nll"], 16)
        self.assertAlmostEqual(comparison["ppl_delta_percent"], 100 * (1 / math.sqrt(2) - 1))

    def test_one_outlier(self):
        self.rows[7] *= 2
        comparison = check.summarize(self.data)["rocket_vs_reference"]["bsp-open"]
        low, high = comparison["omit_one_range_percent"]
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 100 * (2 ** (1 / 31) - 1))

    def test_reject_invalid(self):
        for value in (float("nan"), float("inf"), -1, True):
            self.rows[0] = value
            self.assertRaises(ValueError, check.summarize, self.data)
        self.rows.pop(0)
        self.assertRaises(ValueError, check.summarize, self.data)

    def test_alignment(self):
        self.data["target_positions_zero_based_inclusive"] = [256, 510]
        self.assertRaises(ValueError, check.summarize, self.data)
