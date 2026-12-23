"""Deals are solved once per event and sample count, for all visitors together."""
import unittest
from unittest.mock import MagicMock, patch

import polars as pl

import bridgewebs_postmortem_streamlit as page


def deals(*names):
    return pl.DataFrame({'PBN': list(names), 'Dealer': ['N'] * len(names), 'Vul': ['None'] * len(names)})


class SolvedDealsTests(unittest.TestCase):
    def setUp(self):
        self.handed_over = []

        def analysis(df, solved, sd_productions, **settings):
            self.handed_over.append(solved)
            answer = df.with_columns(pl.lit(sd_productions).alias('Samples'))
            return MagicMock(perform_all_augmentations=lambda: (answer, answer))

        page.solved_events.clear()
        self.addCleanup(page.solved_events.clear)
        patcher = patch.object(page, 'AllAugmentations', analysis)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_second_visitor_gets_the_solved_deals(self):
        first = page.analyze_boards(deals('a', 'b'), 10, None)
        page.analyze_boards(deals('b', 'a'), 10, None)       # another section, the same boards in another order
        self.assertIsNone(self.handed_over[0])
        self.assertTrue(self.handed_over[1].equals(first))

    def test_other_deals_and_another_sample_count_are_solved(self):
        page.analyze_boards(deals('a', 'b'), 10, None)
        page.analyze_boards(deals('a', 'b'), 20, None)
        page.analyze_boards(deals('a', 'c'), 10, None)
        page.analyze_boards(deals('a', 'b').with_columns(pl.lit('Both').alias('Vul')), 10, None)
        self.assertEqual(self.handed_over, [None] * 4)

    def test_only_the_latest_events_are_kept(self):
        with patch.object(page, 'SOLVED_EVENTS_MAX', 2):
            for name in ('a', 'b', 'a', 'c', 'a', 'b'):     # a stays the latest but one, b goes when c comes
                page.analyze_boards(deals(name), 10, None)
        self.assertEqual([solved is None for solved in self.handed_over], [True, True, False, True, False, True])


if __name__ == '__main__':
    unittest.main()
