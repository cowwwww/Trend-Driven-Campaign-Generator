"""Reproducible small seed-set retrieval evaluation; incomplete relevance labels."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ranking import rank_topics, hybrid_rank, tokens
from semantic import similarities


def metrics(results, relevant, k=5):
    tags=[r['tag'] for r in results[:k]]
    hits=[int(t in relevant) for t in tags]
    dcg=sum(hit/math.log2(i+2) for i,hit in enumerate(hits))
    ideal=sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
    pairs=[(set(tokens(a)),set(tokens(b))) for i,a in enumerate(tags) for b in tags[i+1:]]
    overlap=sum(len(a&b)/max(1,len(a|b)) for a,b in pairs)/max(1,len(pairs))
    return {'precision_at_5':sum(hits)/k,'ndcg_at_5':dcg/ideal if ideal else 0,'token_overlap':overlap}


def run(dense=False):
    root=Path(__file__).resolve().parents[1]
    topics=json.loads((root/'data/topics.json').read_text())['topics']
    cases=json.loads((root/'evaluation/queries.json').read_text())
    known={t['tag'] for t in topics}
    rows=[]
    for case in cases['queries']:
        relevant=set(case['relevant']) & known
        start=time.monotonic()
        methods={'popularity':topics[:5],'bm25_diversity':rank_topics(topics,case['query'])}
        if dense:
            scores=similarities(topics,case['query'],os.environ['OPENAI_API_KEY'])
            if scores is None: raise ValueError('Dense index unavailable')
            methods['dense_only']=[{'tag':tag} for tag in sorted(scores,key=scores.get,reverse=True)[:5]]
            methods['hybrid_no_diversity']=hybrid_rank(topics,case['query'],scores,diversity=False)
            methods['hybrid_diversity']=hybrid_rank(topics,case['query'],scores)
        rows.append({'query':case['query'],'judged_relevant_in_corpus':sorted(relevant),'seconds_all_methods':round(time.monotonic()-start,3),'methods':{name:{**metrics(result,relevant),'top_tags':[r['tag'] for r in result]} for name,result in methods.items()}})
    names=rows[0]['methods']
    averages={name:{metric:round(sum(row['methods'][name][metric] for row in rows)/len(rows),4) for metric in ('precision_at_5','ndcg_at_5','token_overlap')} for name in names}
    report={'caveat':cases['purpose'],'query_count':len(rows),'averages':averages,'per_query':rows}
    (root/'evaluation/results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'query_count':len(rows),'averages':averages},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dense',action='store_true');args=parser.parse_args();run(args.dense)
