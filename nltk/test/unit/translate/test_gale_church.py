"""
Tests for gale_church sentence alignment.
"""

import unittest

from nltk.translate.gale_church import align_blocks


class TestGaleChurch(unittest.TestCase):
    def test_align_blocks(self):
        # From the module docstring examples.
        self.assertEqual(align_blocks([5, 5, 5], [7, 7, 7]), [(0, 0), (1, 1), (2, 2)])
        self.assertEqual(align_blocks([10, 5, 5], [12, 20]), [(0, 0), (1, 1), (2, 1)])
        self.assertEqual(align_blocks([12, 20], [10, 5, 5]), [(0, 0), (1, 1), (1, 2)])
        self.assertEqual(
            align_blocks([10, 2, 10, 10, 2, 10], [12, 3, 20, 3, 12]),
            [(0, 0), (1, 1), (2, 2), (3, 2), (4, 3), (5, 4)],
        )

    def test_align_blocks_with_large_mismatch(self):
        # A very long sentence with no counterpart should not erase the other
        # alignments.  Regression test for a case where the match probability
        # underflowed to zero and the DP treated an impossible cell as free.
        self.assertEqual(
            align_blocks([60, 40, 400], [60, 40]),
            [(0, 0), (1, 0), (2, 1)],
        )
        # The #1293 case: the 500-500 link must not be dropped.
        self.assertEqual(align_blocks([500, 299], [500]), [(0, 0), (1, 0)])
