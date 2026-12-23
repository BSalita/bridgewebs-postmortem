"""A board where the pair got an average is not in the report; the page says so."""
import unittest
from unittest.mock import patch

import polars as pl

import bridgewebs_postmortem_streamlit as page


class AverageTests(unittest.TestCase):
    def report(self, pair):
        table = {'headers': [{'name': name} for name in ('PairId_NS', 'PairId_EW', 'Contract')], 'rows': [['1', '11', '-'], ['2', '12', '3NT']]}
        played = {**table, 'rows': [['1', '12', '4S'], ['2', '11', '4S']]}
        df = pl.DataFrame({'Board': [8, 8, 9], 'PairId_NS': ['1', '2', '2'], 'PairId_EW': ['12', '11', '12'], 'ScoreTable': [played, played, table]})
        state = type('State', (), {'df': df, 'pair_direction': 'NS', 'pair_id': pair})()
        with patch.object(page.st, 'session_state', state), patch.object(page.st, 'info') as said, patch.object(page.st, 'markdown'), \
                patch.object(page.PBNResultsCalculator, 'write_standard_report') as written:
            object.__new__(page.PBNResultsCalculator).write_report()
        written.assert_called_once()
        return said.call_args

    def test_the_pair_with_the_average_is_told(self):
        self.assertIn('board 9', self.report('1').args[0])

    def test_nobody_else_is(self):
        self.assertIsNone(self.report('2'))


if __name__ == '__main__':
    unittest.main()
