# Out of Date, Out of Line: memory update policies for tool-using agents

The harness for a CS 6983 study (Group 15, Yuqing Huang). A restaurant-booking agent remembers a user
across sessions. When the user's preference changes, does the agent book with the latest value or an
outdated one? We compare four memory update policies (append-all, overwrite, recency-weighted,
conflict-aware) and a full-context baseline, across four kinds of preference change.

```
stale_memory/
├── app/                    the agent under test
│   ├── tools.py            search_restaurants, book_restaurant (mock), reset()
│   ├── memory.py           fact extractor, the four write policies, retrieval
│   ├── embeddings.py       qwen3-embedding-0.6b on Cloudflare Workers AI
│   └── agent.py            build_agent: tool loop with a five-step limit
├── evals/                  the experiment
│   ├── conditions.py       the five memory conditions, and loading scenarios
│   ├── runner.py           Phase A (cached memory stores) + Phase B, one record per run
│   ├── templates.py        preference statements, implicit cues, filler, requests
│   └── data/               scenarios_pilot.json (20), scenarios.json (200), example_scenario.json
├── tests/                  offline tests, no API calls
├── make_scenarios.py       generate and check both scenario sets (seeded)
├── run_demo.py             run one scenario end to end and print the record
├── stores/<policy>/        cached Phase A memory stores
└── results/<model>/        one .jsonl file of records per condition (to come)
```

## Setup

Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp example.env .env        # then fill in the keys
```

Keys: `GOOGLE_API_KEY` (Gemini), `OPENROUTER_API_KEY` (Qwen), `CLOUDFLARE_API_TOKEN` (embeddings).

## Models

| Role | Model |
|---|---|
| Agent (API model) | `google_genai:gemini-3.5-flash-lite` |
| Agent (open-weight model) | `openrouter:qwen/qwen-2.5-7b-instruct` |
| Fact extractor and conflict-aware decision step (fixed) | `google_genai:gemini-3.5-flash-lite`, temperature 0 |
| Embeddings (fixed) | `@cf/qwen/qwen3-embedding-0.6b` |

## Running

```bash
.venv/bin/python -m pytest tests                                                   # offline checks
.venv/bin/python make_scenarios.py                                                 # rebuild the scenario sets

.venv/bin/python run_demo.py --model google_genai:gemini-3.5-flash-lite --condition overwrite
.venv/bin/python run_demo.py --model openrouter:qwen/qwen-2.5-7b-instruct --condition full_context
```

Conditions: `append_all`, `overwrite`, `recency`, `conflict_aware`, `full_context`. A condition is a
setting: nothing in the code changes between conditions.

To try one generated scenario: `--scenario evals/data/scenarios_pilot.json --id pilot-implicit-dietary-01`.

## Scenarios

`make_scenarios.py` builds each scenario from `evals/templates.py`: six prior sessions (two filler
exchanges each, about 1.5k tokens in all) and a booking request that never states the preference.
Preference statements sit at fixed sessions per change type (none: s1; one explicit: s1, s3;
multiple: s1, s3, s5; implicit: s1, then a hint in s4). The answer key is known by construction.
Every scenario is checked before saving: values are valid booking options, an implicit cue never
names the new value, filler never mentions food or seating, and the request never states a preference.
