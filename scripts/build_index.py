"""Stream a Kaggle YouTube CSV into SQLite, deduplicate snapshots, export topic evidence."""
import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path

SOURCE = 'https://www.kaggle.com/datasets/datasnaek/youtube-new'


def build(source, destination):
    source, destination = Path(source), Path(destination)
    rows = 0
    with tempfile.TemporaryDirectory() as temporary:
        db = sqlite3.connect(str(Path(temporary) / 'videos.db'))
        db.execute('CREATE TABLE videos (id TEXT PRIMARY KEY, date TEXT, tags TEXT, likes INTEGER)')
        with source.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                rows += 1
                date = row['trending_date']
                date = f'20{date[:2]}-{date[6:8]}-{date[3:5]}'
                likes = max(0, int(row.get('likes') or 0))
                db.execute('INSERT INTO videos VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET date=excluded.date,tags=excluded.tags,likes=excluded.likes WHERE excluded.date>videos.date', (row['video_id'], date, row['tags'], likes))
                if rows % 10000 == 0:
                    db.commit()
        db.commit()
        scores, counts = defaultdict(int), defaultdict(int)
        for tags, likes in db.execute('SELECT tags,likes FROM videos'):
            for tag in {t.strip().strip('"').lower() for t in tags.split('|')}:
                if len(tag) > 2 and tag not in {'[none]', 'nan'}:
                    scores[tag] += likes
                    counts[tag] += 1
        count, first, last = db.execute('SELECT count(*),min(date),max(date) FROM videos').fetchone()
        db.close()
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    result = {'metadata': {'source': SOURCE, 'license': 'CC0: Public Domain (Kaggle listing)', 'region': 'CA', 'historical': True, 'snapshot_rows': rows, 'unique_videos': count, 'latest_snapshot_range': [first,last], 'sha256': digest.hexdigest(), 'aggregation': 'Latest observation per video; likes summed per distinct tag; minimum 3 videos.'}, 'topics': [{'tag': tag, 'score': scores[tag], 'video_count': counts[tag]} for tag in sorted(scores, key=lambda t: (-scores[t], t)) if counts[tag] >= 3]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')))
    return result['metadata']

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv')
    parser.add_argument('--output', default='data/topics.json')
    args = parser.parse_args()
    print(json.dumps(build(args.csv, args.output), indent=2))
