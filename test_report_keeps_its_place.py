"""The browser keeps the report's tables as long as the report keeps its place on the page. Preparing a game must not move it."""
import pathlib
import unittest
from unittest.mock import MagicMock, patch

import polars as pl
import streamlit as st
from streamlit.testing.v1 import AppTest

import bridgewebs_postmortem_streamlit as page_module
import mlBridge.mlBridgeAugmentLib as augment
import mlBridge.mlBridgeBWLib as reader
from mlBridge.mlBridgePostmortemLib import PostmortemBase
from test_page_game_switch import event


def _report(page):
    """In place of the report's tables."""
    st.container().text(f'Report for {st.session_state.player_name}')


class ReportPlaceTests(unittest.TestCase):
    def setUp(self):
        results, rows = event('20260101_1', [1, 2])
        results['']['north_south_results'] = pl.DataFrame({
            'pair_number': ['1', '2'], 'players': ['Anna First & Bert Second', 'Carl Tenth & Dora Tenth'], 'direction': ['North/South'] * 2})
        self.solving = MagicMock(side_effect=lambda df, solved, **settings: MagicMock(perform_all_augmentations=lambda: (df, df.select('Board'))))
        for patcher in (
            patch.object(reader, 'BridgeWebResultsParser', lambda url: MagicMock(get_all_results=lambda: results)),
            patch.object(reader, 'read_pbn_file_from_url', lambda url, msec: ''),
            patch.object(reader, 'merge_parsed_and_pbn_dfs', lambda url, boards, parsed: rows),
            patch.object(augment, 'AllAugmentations', self.solving),
            patch('polars.DataFrame.write_parquet'),        # the page saves the game for the other services
            patch.object(PostmortemBase, 'write_standard_report', _report),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.page = AppTest.from_file(str(pathlib.Path(page_module.__file__)), default_timeout=60).run()
        self.page.sidebar.button(key='create_sidebar_go_button_key').click().run()

    def click(self, widget, player):
        """The report's place in the main window after a click."""
        widget.run()
        self.assertEqual(([one.value for one in self.page.exception], [one.value for one in self.page.error]), ([], []))
        places = [place for place, block in self.page.main.children.items()
                  if any(node.type == 'text' and node.value == f'Report for {player}' for node in block)]
        self.assertEqual(len(places), 1)
        return places[0]

    def test_the_report_stays_where_it_is(self):
        name = lambda text: self.page.sidebar.text_input(key='player_name_filter').input(text)
        pick = lambda player: self.page.sidebar.selectbox(key='selected_player_key').select(player)
        sql = lambda: self.page.sidebar.checkbox(key='sql_query_checkbox')
        places = [
            self.click(name('Anna'), 'Anna First'),         # one match opens at once
            self.click(sql().check(), 'Anna First'),
        ]
        name('Tenth').run()                                 # two matches
        places += [
            self.click(pick('Dora Tenth'), 'Dora Tenth'),
            self.click(sql().uncheck(), 'Dora Tenth'),
            self.click(self.page.sidebar.button(key='Summarize_Briefly').click(), 'Dora Tenth'),
        ]
        self.assertEqual(len(set(places)), 1, places)
        self.assertEqual(self.solving.call_count, 1)

    def test_the_first_player_can_be_picked_from_several(self):
        self.page.sidebar.text_input(key='player_name_filter').input('Tenth').run()
        place = self.click(self.page.sidebar.selectbox(key='selected_player_key').select('Carl Tenth'), 'Carl Tenth')
        self.assertEqual(self.click(self.page.sidebar.checkbox(key='sql_query_checkbox').check(), 'Carl Tenth'), place)
        self.assertEqual(self.solving.call_count, 1)


if __name__ == '__main__':
    unittest.main()
