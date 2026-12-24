"""The page answers from the event and player that are open, never from the ones before."""
import unittest
from unittest.mock import MagicMock, patch

import polars as pl

import bridgewebs_postmortem_streamlit as page
import test_page_sql_own_tables as sql_checks


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def event(name, boards):
    """An event's tables (what the results page gives) and its analyzed rows."""
    rows = pl.DataFrame({
        'Board': [board for board in boards for _ in range(2)], 'PairId_NS': ['1', '2'] * len(boards),
        'PBN': [f'N:{board}' for board in boards for _ in range(2)], 'Dealer': ['N'] * 2 * len(boards), 'Vul': ['None'] * 2 * len(boards),
        'PairId_EW': ['11', '12'] * len(boards), 'Contract': ['3NN'] * 2 * len(boards), 'Declarer_Direction': ['N'] * 2 * len(boards),
    })
    pairs = lambda direction, numbers: pl.DataFrame({
        'pair_number': numbers, 'players': [f'{direction}{n} A & {direction}{n} B' for n in numbers], 'direction': [direction] * 2})
    info = pl.DataFrame({'results_session': [name], 'club': ['testclub']})
    return {'': {'north_south_results': pairs('North/South', ['1', '2']), 'east_west_results': pairs('East/West', ['11', '12']),
                 'tournament_info': info, 'msec': '1'}}, rows


class GameSwitchTests(unittest.TestCase):
    def setUp(self):
        self.state = SessionState(single_dummy_sample_count=10, show_sql_query=False, main_section_container=MagicMock(),
                                  con_register_name='self')
        self.events = {'https://example.test/1': event('20260101_1', [1, 2]), 'https://example.test/2': event('20260102_1', [7])}
        for patcher in (
            patch.object(page.st, 'session_state', self.state),
            patch.object(page, 'read_configs'), patch.object(page, 'save_augmented_df_to_cache'),
            patch.object(page.streamlitlib, 'ShowDataFrameTable'),
            patch.object(page, 'read_pbn_file_from_url', lambda url, msec: ''),
            patch.object(page, 'BridgeWebResultsParser', lambda url: MagicMock(get_all_results=lambda: self.events[url][0])),
            patch.object(page, 'merge_parsed_and_pbn_dfs', lambda url, boards, results: self.events[self.state.game_results_url][1]),
            patch.object(page, 'AllAugmentations', lambda df, solved, **settings: MagicMock(
                perform_all_augmentations=lambda: (df, df.select('Board')))),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def open(self, url):
        self.state.create_sidebar_text_input_url_key = url
        page.change_game_state()

    def pick(self, player):
        self.state.selected_player_key = player
        page.player_selection_on_change()

    def rows(self):
        """Read once as a report table and once as the visitor's SQL."""
        app = object.__new__(page.PBNResultsCalculator)
        sql = 'SELECT Board, PairId_NS FROM self WHERE Boards_I_Played ORDER BY Board'
        answers = [app.ShowDataFrameTable(None, 'report', query=sql).rows(), page.ShowDataFrameTable(None, 'sql', query=sql).rows()]
        self.assertEqual(answers[0], answers[1])
        return answers[0]

    def test_each_event_and_player_shows_its_own_rows(self):
        self.open('https://example.test/1')
        self.pick('North/South1 A')
        self.assertEqual(self.rows(), [(1, '1'), (2, '1')])
        self.pick('North/South2 A')
        self.assertEqual(self.rows(), [(1, '2'), (2, '2')])
        self.open('https://example.test/2')
        self.pick('North/South1 A')
        self.assertEqual(self.rows(), [(7, '1')])

    def test_the_event_before_is_gone_until_a_player_is_picked(self):
        self.open('https://example.test/1')
        self.pick('North/South1 A')
        self.open('https://example.test/2')
        with patch.object(page.st, 'info') as waiting:
            self.assertIsNone(object.__new__(page.PBNResultsCalculator).ShowDataFrameTable(None, 'report', query='SELECT Board FROM self'))
        waiting.assert_called_once()

    def test_a_choice_that_is_stopped_shows_the_player_before(self):
        """A click ends the run that is making the table."""
        self.open('https://example.test/1')
        self.pick('North/South1 A')
        with patch.object(page, 'open_game_table', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.pick('North/South2 A')
        self.assertEqual(self.rows(), [(1, '1'), (2, '1')])
        self.assertEqual((self.state.player_name, self.state.pair_id), ('North/South1 A', '1'))

    def test_the_first_choice_that_is_stopped_opens_nothing(self):
        self.open('https://example.test/1')
        with patch.object(page, 'open_game_table', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.pick('North/South1 A')
        self.assertIsNone(self.state.get('session_id'))
        self.pick('North/South1 A')
        self.assertEqual(self.rows(), [(1, '1'), (2, '1')])

    def next_run(self, name):
        """The sidebar of the next run, with name in the box, finishes what a click had stopped."""
        self.state.app_datetime = ''
        with (patch.object(page.st, 'sidebar') as sidebar, patch.object(page.st, 'number_input', return_value=10),
              patch.object(page.streamlitlib, 'render_memory_sidebar_caption'),
              patch.object(page.streamlitlib, 'filter_name_list', lambda names, query: [one for one in names if query in one])):
            sidebar.text_input.return_value = name
            page.create_sidebar()

    def test_the_next_run_finishes_a_choice_that_was_stopped(self):
        self.open('https://example.test/1')
        for name, player, pair in (('South1 A', 'North/South1 A', '1'), ('South', 'North/South2 A', '2')):       # one match, several matches
            with self.subTest(name=name):
                with patch.object(page, 'open_game_table', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                    self.pick(player)
                self.next_run(name)
                self.assertEqual((self.rows(), self.state.player_name), ([(1, pair), (2, pair)], player))
        with patch.object(page, 'open_game_table') as again:
            self.next_run('South')
        again.assert_not_called()

    def test_the_next_run_reads_an_event_whose_reading_was_stopped(self):
        self.open('https://example.test/1')
        self.pick('North/South1 A')
        with patch.object(page, 'BridgeWebResultsParser', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.open('https://example.test/2')
        self.next_run('South1 A')
        self.assertEqual((self.rows(), self.state.session_id), ([(7, '1')], '20260102_1'))
        with patch.object(page, 'BridgeWebResultsParser', side_effect=ValueError('x')) as parser:       # not asked again with every click
            self.open('https://example.test/1')
            self.next_run('South1 A')
        parser.assert_called_once()

    def test_the_connection_is_locked_after_every_switch(self):
        def locked():
            connection = self.state.db_connection
            sql_checks.PageSqlTests('test_connection_opened_by_the_page_class').check(lambda: connection)

        self.open('https://example.test/1')
        self.pick('North/South1 A')
        locked()
        self.pick('North/South2 A')
        locked()
        self.open('https://example.test/2')
        self.pick('North/South1 A')
        locked()


if __name__ == '__main__':
    unittest.main()
