"""An address outside bridgewebs.com is not opened, and the page says why."""
import unittest
from unittest.mock import MagicMock, patch

import bridgewebs_postmortem_streamlit as page
from test_page_game_switch import SessionState


class OtherAddressTests(unittest.TestCase):
    def test_the_page_says_what_it_reads(self):
        for address in ('https://example.com/?pid=display_rank&event=1&club=x', 'http://127.0.0.1:1/', 'www.bridgewebs.com/x'):
            state = SessionState(create_sidebar_text_input_url_key=address, main_section_container=MagicMock(), single_dummy_sample_count=10)
            with self.subTest(address=address), patch.object(page.st, 'session_state', state), patch.object(page, 'read_configs'), \
                    patch.object(page.st, 'error') as error, patch.object(page.st, 'text'), patch.object(page.st, 'spinner', MagicMock()), \
                    patch('requests.Session.send', side_effect=AssertionError('opened')) as opened:
                page.change_game_state()
            opened.assert_not_called()
            self.assertIn('Only results pages of bridgewebs.com are read', ' '.join(call.args[0] for call in error.call_args_list))


if __name__ == '__main__':
    unittest.main()
