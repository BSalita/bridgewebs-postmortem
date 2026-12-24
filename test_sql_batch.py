"""POST /bridgewebs/sql-batch: a report's statements on one copy of the dataframe."""
import os
import time
import unittest
from unittest.mock import patch

import polars as pl
from fastapi.testclient import TestClient

import bridgewebs_postmortem_api_server as api
import bridgewebs_postmortem_service as service

FRAME = pl.DataFrame({'Board': [1, 2, 3]})
LONG = 'SELECT COUNT(*) AS n FROM self, range(60000) a, range(60000) b WHERE hash(a.range, b.range) = 1'


class SqlBatchTests(unittest.TestCase):
    def test_a_failing_statement_marks_only_its_own_slot(self):
        got = service.run_sql_batch(FRAME, [
            'SELECT COUNT(*) AS n FROM self', 'SELECT No_Such_Column FROM self', 'DROP TABLE self',
            "SELECT * FROM read_text('README.md')", "SELECT 'NaN'::DOUBLE AS x FROM self", 'SELECT MAX(Board) AS m',
        ], {})
        self.assertEqual([('error' in one) for one in got], [False, True, True, True, True, False])
        self.assertIn('No_Such_Column', got[1]['error'])
        self.assertEqual((got[0]['rows'], got[5]['rows']), ([{'n': 3}], [{'m': 3}]))
        self.assertTrue(all('elapsed_s' in one for one in got))

    def test_the_same_answer_as_one_by_one(self):
        for sql in ('SELECT Board, range AS n FROM self, range(3) ORDER BY Board, n', 'SELECT Board FROM self ORDER BY Board'):
            for limit in (2, 3, 500):
                one, (batch,) = service.run_sql(FRAME, sql, {}, limit=limit), service.run_sql_batch(FRAME, [sql], {}, limit=limit)
                batch.pop('elapsed_s')
                self.assertEqual(one, batch)

    def test_all_statements_together_get_one_time_limit(self):
        with patch.dict(os.environ, {'STATS_SQL_TIMEOUT_S': '0.5'}):
            began = time.monotonic()
            first, *late = service.run_sql_batch(FRAME, ['SELECT COUNT(*) AS n FROM self'] + [LONG] * 6, {})
        self.assertLess(time.monotonic() - began, 6 * 0.5)
        self.assertEqual(first['rows'], [{'n': 3}])
        self.assertTrue(all('stopped after' in one['error'] for one in late))

    def test_the_answers_together_have_a_maximum(self):
        with patch.object(service, 'MAX_BATCH_CHARS', 40):
            got = service.run_sql_batch(FRAME, ['SELECT Board FROM self', 'SELECT Board FROM self', 'SELECT 1 AS n FROM self LIMIT 0'], {})
        self.assertEqual([('error' in one) for one in got], [False, True, True])

    def test_more_statements_than_any_report_has_are_refused(self):
        for count, status in ((service.MAX_BATCH_STATEMENTS, 200), (service.MAX_BATCH_STATEMENTS + 1, 422)):
            with patch.object(service, 'load_postmortem', return_value=(FRAME, {})):
                got = TestClient(api.app).post('/bridgewebs/sql-batch', json={'statements': ['SELECT 1 AS n FROM self LIMIT 1'] * count, 'player_name': 'A Player'})
            self.assertEqual(got.status_code, status)

    def test_the_route_loads_once(self):
        with patch.object(service, 'load_postmortem', return_value=(FRAME, {'who': 1})) as load:
            got = TestClient(api.app).post('/bridgewebs/sql-batch', json={'statements': ['SELECT Board FROM self', 'SELECT 1 AS one FROM self'], 'player_name': 'A Player'})
        self.assertEqual((got.status_code, load.call_count, got.json()['meta']), (200, 1, {'who': 1}))
        self.assertEqual(len(got.json()['results']), 2)

    def test_an_empty_batch_is_refused(self):
        self.assertEqual(TestClient(api.app).post('/bridgewebs/sql-batch', json={'statements': [], 'player_name': 'A Player'}).status_code, 422)


if __name__ == '__main__':
    unittest.main()
