import json
import tempfile
import unittest
from pathlib import Path
from ranking import rank_topics
from scripts.build_index import build
from data_processor import validate_generated_campaign

class RankingTests(unittest.TestCase):
    def test_relevance_beats_unrelated_popularity(self):
        topics=[{'tag':'football', 'score':10000000},{'tag':'python tutorial','score':10}]
        result=rank_topics(topics, 'Python course')
        self.assertEqual(result[0]['tag'],'python tutorial')
        self.assertEqual(len(result),1)

    def test_no_match_is_explicit(self):
        result=rank_topics([{'tag':'music','score':100}], 'coffee')
        self.assertIn('no lexical match',result[0]['match_status'])
        self.assertEqual(result[0]['relevance'],0)

    def test_empty_and_determinism(self):
        self.assertEqual(rank_topics([], 'test'),[])
        rows=[{'tag':x,'score':20} for x in ['coding python','python coding','python tips','python beginners']]
        result=rank_topics(rows,'python',3)
        self.assertEqual(result,rank_topics(list(reversed(rows)),'python',3))
        self.assertNotEqual(result[1]['tag'],'python coding')

    def test_repeated_video_snapshot_is_not_double_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'input.csv'; target=Path(folder)/'topics.json'
            source.write_text('video_id,trending_date,tags,likes\na,17.14.11,python|python,5\na,17.15.11,python,12\nb,17.14.11,python,2\nc,17.14.11,python,3\n')
            metadata=build(source,target)
            self.assertEqual(metadata['snapshot_rows'],4)
            self.assertEqual(metadata['unique_videos'],3)
            self.assertEqual(json.loads(target.read_text())['topics'][0]['score'],17)

    def test_rejects_invented_topic(self):
        with self.assertRaises(ValueError):
            validate_generated_campaign({'videos':[{'trend':'invented'}]*5},[{'tag':'music'}])
