import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import data_processor as engine


class CampaignTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.csv = Path(folder.name) / 'trends.csv'
        for key, value in [('CSV_PATH', str(self.csv)), ('_trends_cache', None), ('OPENAI_API_KEY', '')]:
            setting = patch.object(engine, key, value)
            setting.start()
            self.addCleanup(setting.stop)

    def test_tag_ranking(self):
        self.csv.write_text('tags,likes\nDesign|Tech,5\ntech,12\n[none],999\n')
        self.assertEqual(engine.get_top_trends(), [
            {'tag': 'tech', 'score': 17}, {'tag': 'design', 'score': 5}])

    def test_empty_topic_pool_still_returns_five_drafts(self):
        self.csv.write_text('tags,likes\n[none],12\n')
        result = engine.generate_campaign('Notebook', '', 'students', 'awareness')
        self.assertEqual([v['schedule_day'] for v in result['videos']], [1, 3, 5, 8, 12])
        for video in result['videos']:
            self.assertTrue(video['script']['hook'])
            self.assertIn('No model fit score', video['algorithm_analysis'])
