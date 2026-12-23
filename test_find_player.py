"""The player who is asked for is found, not one with a longer name."""
import unittest

import polars as pl

import bridgewebs_postmortem_service as service

NAMES = ["Ann Lee", "Joann Leeds", "John Smith", "John Smithson", "Mary Kelly", "Paul Kelly", "Zoë O'Hara"]     # invented


class FindPlayerTests(unittest.TestCase):
    def test_one_player(self):
        for asked, found in {
            "Ann Lee": "Ann Lee", "ann  LEE": "Ann Lee", "Lee, Ann": "Ann Lee", "John Smith": "John Smith", "Smithson": "John Smithson",
            "Mary": "Mary Kelly", "zoe o'hara": "Zoë O'Hara", "Jhon Smithson": "John Smithson", "Leed": "Joann Leeds",
        }.items():
            with self.subTest(asked=asked):
                self.assertEqual(service.find_player(NAMES, asked), found)

    def test_several_players(self):
        for asked, matches in {"Kelly": ["Mary Kelly", "Paul Kelly"], "John": ["John Smith", "John Smithson"]}.items():
            with self.subTest(asked=asked), self.assertRaises(ValueError) as refused:
                service.find_player(NAMES, asked)
            self.assertIn(str(matches), str(refused.exception))

    def test_nobody(self):
        for asked in ("", "?", "Xavier Quill"):
            with self.subTest(asked=asked), self.assertRaises(ValueError):
                service.find_player(NAMES, asked)

    def test_the_report_is_of_the_player_asked_for(self):
        frame = pl.DataFrame({
            "Board": [1, 1], "Contract": ["3NN", "3NN"], "Declarer_Direction": ["N", "N"], "PairId_NS": ["1", "2"], "PairId_EW": ["3", "4"],
            "Player_Name_N": ["John Smithson", "John Smith"], "Player_Name_S": ["Mary Kelly", "Paul Kelly"],
            "Player_Name_E": ["Ann Lee", "Joann Leeds"], "Player_Name_W": ["A B", "C D"],
        })
        mine, meta = service.personalize(frame, "John Smith")
        self.assertEqual((meta["player_name"], meta["pair_number"], meta["partner_name"]), ("John Smith", "2", "Paul Kelly"))
        self.assertEqual(mine.filter("Boards_I_Played")["PairId_NS"].to_list(), ["2"])


if __name__ == "__main__":
    unittest.main()
