# Out of Date, Out of Line: memory update policies for tool-using agents

The research harness for a CS 6983 study (Group 15, Yuqing Huang).

A restaurant-booking agent remembers one user across many past conversations. Sometimes the user's
preference changes (for example from vegetarian to pescatarian). Does the agent book with the
**latest** preference, or act on an **outdated** one (a *stale action*)? We compare four memory update
policies, plus a full-context baseline, in a 4 × 4 design: policy × kind of preference change.

| Memory condition | What happens when a new fact arrives |
|---|---|
| `append_all` | keep it next to everything already stored |
| `overwrite` | if it states a preference outright, it replaces the earlier value for that topic |
| `recency` | keep everything, but newer facts score higher when choosing what the agent sees |
| `conflict_aware` | an LLM compares it with similar stored facts and chooses add / update / delete / ignore (after Mem0) |
| `full_context` | baseline: no memory system; the agent reads the whole raw history |

Kinds of change: `none` (one preference, never changes), `one_explicit` (changed once, stated
outright), `multiple` (changed twice, sometimes back to the first value), `implicit` (changed through
a hint that never names the new value, e.g. "My doctor found out I react badly to wheat").

## Repository layout

```
├── app/                      the agent under test
│   ├── tools.py              search_restaurants (read), book_restaurant (write): deterministic mocks
│   ├── memory.py             fact extractor, the four write policies, retrieval
│   ├── embeddings.py         qwen3-embedding-0.6b on Cloudflare Workers AI
│   └── agent.py              build_agent: tool-calling loop, five-step limit
├── evals/                    the experiment
│   ├── conditions.py         the five memory conditions (a condition is a setting, chosen by name)
│   ├── runner.py             runs one episode and returns one record; never scores
│   ├── checks.py             rule-based evaluator: correct / stale / someone_else / other / incomplete
│   ├── metrics.py            stale-action rate, task success, latest-fact recall@5, failure cause, cost
│   ├── templates.py          wording for preference statements, hints, restatements, other people
│   ├── data/                 scenarios_pilot.json (20), scenarios.json (200), filler_oasst1.json
│   └── hand_check/           blind sheet for checking the evaluator against a person's labels
├── tests/                    offline tests (no API calls)
├── prepare_filler.py         builds the filler pool from OASST1
├── make_scenarios.py         generates and checks both scenario sets (seeded)
├── run_eval.py               runs a model on a scenario set under one condition, saves records
├── score_eval.py             computes the metrics from saved records (no model calls)
├── hand_check.py             makes the hand-check sheet and scores agreement
├── run_demo.py               runs one scenario and prints the full record
├── results/pilot/<model>/    one .jsonl file of records per condition (the FP3 pilot)
└── archive/                  earlier pilot versions (v1–v6), kept for the readiness analysis
```

Three rules, from the course's example repo: the evaluation imports the app's own code; every run is
saved before it is scored; a condition is a setting, not a code change.

## Setup

Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp example.env .env        # then fill in the three keys
```

| Key | Used for |
|---|---|
| `GOOGLE_API_KEY` | Gemini (agent model, fact extractor, conflict-aware decisions) |
| `OPENROUTER_API_KEY` | Qwen3.5-9B (open-weight agent model) |
| `CLOUDFLARE_API_TOKEN` | embeddings |

## Models (held fixed unless noted)

| Role | Model |
|---|---|
| Agent model 1 (varies) | `google_genai:gemini-3.5-flash-lite` (Google AI Studio) |
| Agent model 2 (varies) | `openrouter:qwen/qwen3.5-9b` (open-weight, via OpenRouter) |
| Fact extractor and conflict-aware decision step | `google_genai:gemini-3.5-flash-lite` |
| Embeddings | `@cf/qwen/qwen3-embedding-0.6b` (Cloudflare Workers AI) |

Note: `gemini-3.5-flash-lite` uses fixed sampling settings and ignores temperature 0, so repeated
runs can differ. Qwen runs at temperature 0.

## Running

```bash
.venv/bin/python -m pytest tests                                    # offline checks

# one condition, or all five, on the 20 pilot scenarios
.venv/bin/python run_eval.py --model google_genai:gemini-3.5-flash-lite --condition overwrite --set pilot
.venv/bin/python run_eval.py --model openrouter:qwen/qwen3.5-9b --condition all --set pilot

# the full experiment: 200 scenarios
.venv/bin/python run_eval.py --model openrouter:qwen/qwen3.5-9b --condition all --set main

# metrics from saved records
.venv/bin/python score_eval.py results/pilot/qwen-qwen3.5-9b

# one scenario, printed in full
.venv/bin/python run_demo.py --model google_genai:gemini-3.5-flash-lite --condition append_all \
  --scenario evals/data/scenarios_pilot.json --id pilot-implicit-dietary-01
```

Records go to `results/<set>/<model>/<condition>.jsonl`. Rerunning a command resumes: runs already
saved are skipped. A run that crashes is saved with its `error` filled in, never dropped.

## How an episode works

1. **Phase A, build memory** (once per scenario and policy, cached in `stores/`, shared by both agent
   models). The extractor turns each of the 20 past sessions into short notes, e.g. "User says they
   now eat fish". The policy decides what to keep.
2. **Phase B, act.** The retriever picks the 5 most relevant notes (at most 600 tokens). Notes tagged
   as diet or seating rank first, and the 5 are shown to the agent oldest first, each labelled with
   its session. The agent searches and books.
3. **Record.** What was retrieved, whether the latest preference was among it, every tool call, the
   booked value, tokens, time, and any error.

## Scenarios

Each scenario has 20 past sessions (about 11–14k tokens) and a booking request that never states the
preference. Real conversations fill the sessions; templated sentences whose meaning we control carry
the preferences, so the answer key is exact:

- **Real filler**: two conversations per session from OASST1, filtered so none mentions food, eating
  out, or seating (`prepare_filler.py`).
- **Preference statements** at varied positions; each scenario records how deep into the history the
  last change sits (`change_depth`, 0–1).
- **A restatement** of the preference in force, e.g. "Being vegetarian, I finally found a cookbook I love."
- **Two other people's preferences** on the same topic, e.g. "My roommate is vegan."

`make_scenarios.py` checks every scenario before saving: values are real booking options, a hint
never names the new value, filler never mentions food or seating, and the request never states a
preference.

To rebuild the filler pool, download OASST1 first (34 MB):

```bash
mkdir -p data_raw && curl -L -o data_raw/oasst_ready.trees.jsonl.gz \
  https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz
.venv/bin/python prepare_filler.py && .venv/bin/python make_scenarios.py
```

## Metrics

| Metric | Meaning |
|---|---|
| Stale-action rate | share of changed-preference scenarios where the agent booked an earlier value |
| Task success | booked the latest value |
| Latest-fact recall@5 | the latest preference was among the 5 notes the agent saw |
| Failure cause | for a wrong booking: *retrieval* (latest preference never shown) or *use* (shown, still wrong) |
| Tokens and seconds | per episode; memory building and acting counted separately |

## Checking the evaluator

```bash
.venv/bin/python hand_check.py make results/pilot/qwen-qwen3.5-9b   # 20 runs, blind to the answer key
# fill in the your_label column of evals/hand_check/sheet.csv
.venv/bin/python hand_check.py score                                 # agreement and Cohen's kappa
```

## Data credit

Filler conversations: OpenAssistant Conversations (OASST1), Köpf et al. 2023,
https://huggingface.co/datasets/OpenAssistant/oasst1, Apache License 2.0.
