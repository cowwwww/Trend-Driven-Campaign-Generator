# Trend-Driven Campaign Generator

A Python/FastAPI campaign planner combining historical YouTube topic evidence, hybrid lexical/semantic retrieval and LLM-conditioned creative briefs. The original desktop-inspired frontend is retained; ranking is calculated by the application rather than invented by the language model.

[Portfolio deployment](https://trend-driven-campaign-generator.vercel.app/) · [Original team demo](https://data-hackathon-2026.vercel.app/)

![Original frontend](docs/team-demo.png)

## Retrieval and generation

1. **Offline ingestion:** stream CSV rows into a disk-backed SQLite staging table. Upsert the latest observation per video, preventing repeated daily snapshots from double-counting cumulative likes. Normalize and deduplicate tags, aggregate likes and require at least three contributing videos per topic.
2. **Lexical baseline:** BM25 lexical matching against the product, brief and audience, with `k1=1.5` and `b=0.75`. Match candidates are ranked using 80% normalized BM25 and 20% normalized log engagement. If nothing matches, the application explicitly labels its popularity fallback.
3. **Dense and hybrid retrieval:** a versioned `text-embedding-3-small` index encodes each topic into 256 dimensions. Query embeddings retrieve by cosine similarity. The top 100 dense and top 100 sparse candidates form a union; scores combine 55% non-negative cosine similarity, 30% normalized BM25 and 15% log engagement. Index fingerprints prevent applying vectors to changed or reordered topics. The bundled index contains 23,366 topic vectors in an approximately 11 MB compressed artifact. Missing or unavailable dense retrieval falls back to the lexical baseline.
4. **Diversity:** greedy selection subtracts a 0.25-weighted maximum Jaccard overlap with already selected topic tokens. This reduces near-duplicate angles. These weights are heuristic, not learned or benchmark-optimized.
5. **LLM generation:** OpenAI receives selected topics and evidence, and returns five creative drafts under a strict JSON Schema contract. Pydantic validation rejects unsupported topics and incomplete scripts; retrieved topics are also bound into the JSON Schema enum. A failed contract receives one bounded repair attempt before fallback. The server inserts retrieval explanations itself; the LLM cannot supply ranking scores.
6. **Transparent degradation:** absent credentials, provider errors or invalid output produce explicitly labelled local storyboard templates. Proposed posting windows and milestones are experiments, not forecasts.

[Data pipeline](scripts/build_index.py) · [Ranking](ranking.py) · [Generation](data_processor.py) · [HTTP routes](main.py)

## Dataset and reproducibility

The bundled compact topic index is derived from the Canadian subset of Mitchell J's [Trending YouTube Video Statistics](https://www.kaggle.com/datasets/datasnaek/youtube-new), listed as **CC0: Public Domain** on Kaggle. It contains **40,881 snapshot rows** and **24,427 unique videos**, spanning **14 November 2017–14 June 2018**. It is an archival demonstration corpus, **not a current trend feed**. Tags are creator-supplied and may be noisy or inappropriate; generated drafts require editorial review.

`data/topics.json` includes source URL, input SHA-256, row counts and aggregation semantics. Raw CSV is excluded from Git and deployment. Download `CAvideos.csv` from the source, then rebuild:

```sh
python scripts/build_index.py /path/to/CAvideos.csv
# Optional paid offline build, with OPENAI_API_KEY set:
python scripts/build_embeddings.py
```

The pipeline streams rows and uses disk-backed deduplication; the web service loads only the compact topic index. This demonstrates batch-processing architecture, not a claim that this 40K-row dataset constitutes big data. No distributed-processing, conversion-lift or fine-tuned-model claims are made.

## Run locally

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000. Set `OPENAI_API_KEY` in the server environment for model generation; `OPENAI_MODEL` defaults to `gpt-4o`. Alternatively, `./run.sh` loads an ignored `.env.local`. Keep keys out of frontend assets and source control. Without credentials, the app runs in template mode. Uploaded images are previews only, not model inputs. Up to four PNG/JPEG/WebP files of 2 MB each, 4 MB combined, are accepted. Restart after rebuilding the cached index.

Vercel uses `app.py` and `vercel.json`. Set the key in the project's server environment before deploying. Public production installations should apply persistent abuse controls and provider spend limits; the application does not implement distributed quotas or authentication.

## Verification and limitations

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Tests cover snapshot deduplication, repeated tags, lexical relevance over unrelated popularity, explicit no-match handling, deterministic diversity selection, rejected unsupported model topics and empty-data fallback. GitHub Actions runs the suite. These are correctness checks, not evidence of improved marketing outcomes.

`python scripts/evaluate.py --dense` compares popularity, BM25, dense-only, hybrid and hybrid-plus-diversity retrieval on eight predeclared diagnostic queries. It reports Precision@5, NDCG@5 and pairwise token overlap, retaining every ranked result in `evaluation/results.json`. Labels in `evaluation/queries.json` are author-defined, incomplete and not independently reviewed; this is a smoke evaluation rather than a publication benchmark. Do not interpret unlabelled topics as proven irrelevant or these scores as marketing lift.

Current diagnostic results (8 queries; incomplete seed labels):

| Method | Precision@5 | NDCG@5 | Token overlap |
| --- | ---: | ---: | ---: |
| Popularity | 0.000 | 0.0000 | 0.0000 |
| BM25 + diversity | 0.450 | 0.5452 | 0.1250 |
| Dense only | 0.375 | 0.4536 | 0.1406 |
| Hybrid without diversity | 0.425 | 0.5611 | 0.1812 |
| Hybrid + diversity | 0.375 | 0.5175 | 0.1521 |

The comparison does **not** show uniform improvement from adding embeddings. Hybrid fusion improved discounted ranking over dense-only in this seed set; diversity reduced overlap but also reduced labelled relevance. The application retains diversity for varied creative angles, with this tradeoff made explicit. Larger, independently judged queries are needed before selecting production weights confidently.

The sparse baseline uses English token matching. Dense retrieval can recover semantic neighbors, but creator tags are short and ambiguous; multilingual or product-domain relevance has not been independently validated. Engagement totals are affected by sample frequency and topic breadth. Retrieval scores are not calibrated probabilities. Proper ranking evaluation requires labelled product-topic judgments and held-out comparisons; campaign effectiveness requires controlled real-world experiments.

## Project history and contribution

This portfolio fork preserves the [original team repository](https://github.com/jialucui/data-hackathon-2026) history. Qianhui (Helen) Cao contributed the [initial application and campaign workflow](https://github.com/cowwwww/Trend-Driven-Campaign-Generator/commit/ef5813c) and [revised script generation](https://github.com/cowwwww/Trend-Driven-Campaign-Generator/commit/18c605f). The portfolio extension introduces reproducible ingestion, explicit retrieval algorithms, evidence validation and deployment configuration. The linked original demo remains the team's separate deployment.
