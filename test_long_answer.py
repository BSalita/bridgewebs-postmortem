"""A long answer typed in the SQL box is cut, and the page says so. A report's table is never cut."""
import unittest
from unittest.mock import MagicMock, patch

import polars as pl

import bridgewebs_postmortem_streamlit as page
from test_page_game_switch import SessionState

LONG = "SELECT 'row ' || range AS t FROM self, range(80000)"        # 160,000 rows


class LongAnswerTests(unittest.TestCase):
    def setUp(self):
        self.state = SessionState(main_prompt_chat_input=LONG, sql_query_mode=True, sql_queries=[], player_id='1', con_register_name='self',
                                  show_sql_query=False, df=pl.DataFrame({'Board': [1, 2]}))
        for patcher in (
            patch.object(page.st, 'session_state', self.state), patch.object(page.st, 'container', MagicMock()), patch.object(page.st, 'empty'),
            patch.object(page.st, 'text'), patch.object(page.PBNResultsCalculator, 'process_prompt_macros', lambda app, text: text),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        page.open_game_table(self.state.df, page.open_session_duckdb)

    def shown(self, call):
        with patch.object(page.st, 'info') as note, patch.object(page.st, 'error') as error, patch.object(page.streamlitlib, 'ShowDataFrameTable') as table:
            call()
        error.assert_not_called()
        return table.call_args.args[0].height, [call.args[0] for call in note.call_args_list]

    def test_the_visitor_s_answer_is_cut(self):
        rows, notes = self.shown(lambda: object.__new__(page.PBNResultsCalculator).chat_input_on_submit())
        self.assertEqual((rows, len(notes)), (100_000, 1))
        self.assertIn('first 100,000 rows', notes[0])

    def test_a_short_one_and_a_report_are_whole(self):
        self.state.main_prompt_chat_input = 'SELECT Board'
        self.assertEqual(self.shown(lambda: object.__new__(page.PBNResultsCalculator).chat_input_on_submit()), (2, []))
        self.assertEqual(self.shown(lambda: object.__new__(page.PBNResultsCalculator).ShowDataFrameTable(None, 'sql_query_0', query=LONG)), (160_000, []))


if __name__ == '__main__':
    unittest.main()
