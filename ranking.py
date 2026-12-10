"""Deterministic lexical retrieval, engagement prior and diversity reranking."""
import math
import re
from collections import Counter

STOP = set('a an the and or to for of in with is on my our your this that audience product adult adults learners people general target students'.split())
def tokens(text):
    return [t for t in re.findall(r'[a-z0-9]+', text.lower()) if t not in STOP]


def rank_topics(topics, query, limit=5):
    if not topics:
        return []
    documents = [tokens(t['tag']) for t in topics]
    df = Counter(token for document in documents for token in set(document))
    query_tokens = set(tokens(query))
    average = sum(map(len, documents)) / len(documents) or 1
    scored = []
    max_engagement = max(math.log1p(max(0, t['score'])) for t in topics) or 1
    for topic, document in zip(topics, documents):
        frequencies = Counter(document)
        bm25 = sum(math.log(1 + (len(topics)-df[t]+0.5)/(df[t]+0.5)) * frequencies[t]*2.5/(frequencies[t]+1.5*(0.25+0.75*len(document)/average)) for t in query_tokens if frequencies[t])
        engagement = math.log1p(max(0, topic['score']))/max_engagement
        scored.append({**topic, 'bm25': bm25, 'engagement': engagement})
    maximum = max(t['bm25'] for t in scored) or 1
    matching = [t for t in scored if t['bm25'] > 0]
    pool = matching or scored
    for topic in pool:
        topic['relevance'] = topic['bm25']/maximum
        topic['rank_score'] = .8*topic['relevance'] + .2*topic['engagement']
        topic['match_status'] = 'lexical match' if matching else 'no lexical match; popularity fallback'
    selected = []
    while pool and len(selected) < limit:
        def utility(topic):
            current = set(tokens(topic['tag']))
            overlap = max((len(current & set(tokens(x['tag'])))/max(1,len(current | set(tokens(x['tag'])))) for x in selected), default=0)
            return topic['rank_score'] - .25*overlap
        best = sorted(pool, key=lambda t: (-utility(t),t['tag']))[0]
        selected.append(best)
        pool.remove(best)
    return selected


def hybrid_rank(topics, query, cosine_scores, limit=5, diversity=True):
    """Union sparse/dense candidates; fuse normalized evidence, then diversify."""
    if not cosine_scores:
        return rank_topics(topics, query, limit)
    # Full lexical feature extraction; dense-only candidates need zero lexical evidence.
    lexical = lexical_features(topics, query)
    by_tag = {t['tag']: t for t in topics}
    sparse = sorted(lexical, key=lambda tag: (-lexical[tag]['bm25'],tag))[:100]
    dense = sorted(cosine_scores, key=lambda tag: (-cosine_scores[tag],tag))[:100]
    candidates = sorted(set(sparse) | set(dense))
    max_bm = max((t['bm25'] for t in lexical.values()), default=0) or 1
    max_log = max((math.log1p(max(0,t['score'])) for t in topics), default=0) or 1
    pool=[]
    for tag in candidates:
        row=dict(by_tag[tag])
        row['bm25']=lexical.get(tag,{}).get('bm25',0)
        row['relevance']=row['bm25']/max_bm
        row['semantic_similarity']=max(0,cosine_scores[tag])
        row['engagement']=math.log1p(max(0,row['score']))/max_log
        row['rank_score']=.55*row['semantic_similarity']+.3*row['relevance']+.15*row['engagement']
        row['match_status']='hybrid dense + lexical retrieval'
        pool.append(row)
    selected=[]
    while pool and len(selected)<limit:
        def utility(row):
            terms=set(tokens(row['tag']))
            overlap=max((len(terms & set(tokens(s['tag'])))/max(1,len(terms | set(tokens(s['tag'])))) for s in selected),default=0)
            return row['rank_score']-(.25*overlap if diversity else 0)
        best=sorted(pool,key=lambda row:(-utility(row),row['tag']))[0]
        selected.append(best);pool.remove(best)
    return selected


def lexical_features(topics, query):
    docs=[tokens(t['tag']) for t in topics]
    df=Counter(token for doc in docs for token in set(doc))
    average=sum(map(len,docs))/max(1,len(docs)) or 1
    terms=set(tokens(query))
    output={}
    for topic,doc in zip(topics,docs):
        counts=Counter(doc)
        score=sum(math.log(1+(len(docs)-df[t]+.5)/(df[t]+.5))*counts[t]*2.5/(counts[t]+1.5*(.25+.75*len(doc)/average)) for t in terms if counts[t])
        output[topic['tag']]={**topic,'bm25':score}
    return output
