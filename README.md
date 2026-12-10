# Trend-Driven Campaign Generator

TrentPilot is a Python application that turns YouTube engagement data and a product brief into five short-form campaign scripts. Pandas ranks topics from observed likes. The generator then uses the brief to select creative angles for a particular product and audience.

[Try the original team demo on Vercel](https://data-hackathon-2026.vercel.app/)

![Campaign brief form in the original team demo](docs/team-demo.png)

## From video tags to campaign scripts

1. **Aggregate engagement.** The Python data processor splits each video's pipe-delimited tags, normalises case and accumulates the video's likes against each eligible tag. It ranks tags by total likes. This measures engagement in the input sample and gives frequently occurring tags more opportunities to rank highly.
2. **Condition on the brief.** In model-assisted mode, the generator supplies the leading topics alongside the product details, audience and campaign goal. Its prompt asks the model to weigh trend strength and business fit and choose five distinct angles. Those fit scores are model judgements.
3. **Generate drafts.** The FastAPI application renders the scripts and posting schedule using Jinja templates. A local template generator supports offline demonstrations when a model key is absent or a request fails.

[Ranking and generation code](data_processor.py) · [Routes and form handling](main.py)

### Reading a ranking

If one video tagged *design* and *tech* has five likes, and a second video tagged *tech* has twelve, the aggregate scores are **17 for tech** and **5 for design**. This is the small fixture used in the ranking test. The scores describe the supplied dataset. Campaign fit is assessed separately during generation, and the project has no measured conversion or engagement lift.

## Run locally

From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000. To rank your own data, place a CSV named CA_Trending.csv in the repository root before starting the server. The ranking routine reads the tags and likes columns. Without ranked data the trends table stays empty and the local generator uses a generic topic. Restart the server after replacing the data because the ranking is cached in memory. Local template mode runs without credentials. Model-assisted generation reads OPENAI_API_KEY from the environment.

## Verification

Run the offline checks with `python -m unittest discover -s tests -v`. They cover tag normalisation, cumulative engagement ranking and campaign generation with an empty candidate pool. GitHub Actions runs the suite on pushes and pull requests.

## Project history and contribution

This portfolio fork preserves the history of the [original team repository](https://github.com/jialucui/data-hackathon-2026). Qianhui (Helen) Cao contributed the [initial application and campaign workflow](https://github.com/cowwwww/Trend-Driven-Campaign-Generator/commit/ef5813c) and [revised script generation and environment-based API key loading](https://github.com/cowwwww/Trend-Driven-Campaign-Generator/commit/18c605f). The public demo above is the team deployment.
